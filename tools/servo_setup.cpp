// servo_setup: set up and check the arm's Feetech STS3215 servos from a computer
// (Mac, Linux or the Pi) through the Waveshare bus servo adapter's USB port.
//
// Build:  clang++ -std=c++17 -O2 -Wall tools/servo_setup.cpp -o servo_setup
//         (g++ works too; nothing to link)
//
// Use:    ./servo_setup <port> scan                 who is on the bus?
//         ./servo_setup <port> assign               give every joint its ID, one servo at a time
//         ./servo_setup <port> setid <old> <new>    change one servo's ID
//         ./servo_setup <port> read [ids...]        live position/load/voltage/temp (default 1-6)
//         ./servo_setup <port> wiggle [ids...]      move each servo a little each way and back (default 1-6)
//         ./servo_setup <port> center [ids...]      move to 2048, the middle (ONLY before fitting horns/arm)
//         ./servo_setup <port> relax [ids...]       torque off: the joints go limp
//
// <port>: Mac /dev/cu.usbmodem... or /dev/cu.wchusbserial... (`ls /dev/cu.*` before and
//         after plugging in the adapter);  Linux/Pi /dev/ttyACM0 or /dev/ttyUSB0.
//
// "setid"/"assign" write only the ID and the EEPROM lock. "wiggle"/"center"/"relax" write
// only RAM registers (torque, acceleration, goal), which reset at power-off. Offsets and
// limits are done in software by `python -m jarvis_arm.tools.joint_calib`.

#include <cerrno>
#include <csignal>
#include <signal.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#ifdef __APPLE__
#include <IOKit/serial/ioss.h>   // IOSSIOSPEED: the only way to get 1 Mbaud on macOS
#endif

/**
 * PACKET STRUCTURE (Feetech SCS/STS protocol, same idea as Dynamixel 1.0):
 *   to the servo:   0xFF 0xFF  ID  LEN  INSTRUCTION  PARAM...  CHECKSUM
 *   from the servo: 0xFF 0xFF  ID  LEN  ERROR        DATA...   CHECKSUM
 *   LEN      = number of PARAM (or DATA) bytes + 2
 *   CHECKSUM = ~(ID + LEN + INSTRUCTION/ERROR + every PARAM/DATA byte) & 0xFF
 * READ  params: register address, number of bytes  -> reply has that many DATA bytes
 * WRITE params: register address, the bytes to write -> reply has no DATA
 */

// SERVO INSTRUCTIONS
const uint8_t STS_HEADER    = 0xFF;
const uint8_t STS_PING      = 0x01;
const uint8_t STS_READ      = 0x02;
const uint8_t STS_WRITE     = 0x03;
const uint8_t STS_BROADCAST = 0xFE;   // every servo listens, none replies: never use it to set IDs

// SERVO REGISTERS (STS3215 control table; same numbers as jarvis_arm/drivers/servo_bus.py)
const uint8_t REG_ID       = 0x05;    // EEPROM
const uint8_t REG_TORQUE   = 0x28;    // 40: 0 = limp, 1 = holds position. NEVER write 128 (re-zeros the servo)
const uint8_t REG_ACCEL    = 0x29;    // 41: acceleration, x100 ticks/s^2
const uint8_t REG_GOAL     = 0x2A;    // 42: 2B goal position, 2B time (unused, 0), 2B speed (ticks/s)
const uint8_t REG_LOCK     = 0x37;    // 55: 0 = EEPROM writes are saved, 1 = locked (lost at power-off)
const uint8_t REG_POSITION = 0x38;    // 56: 2B position, 2B speed, 2B load, 1B voltage, 1B temp
const int     STATUS_BYTES = 8;

// The arm's joints and their IDs (must match jarvis_arm/config.yaml)
struct Joint { uint8_t id; const char* name; };
const Joint JOINTS[] = {
  {1, "shoulder_pan"}, {2, "shoulder_lift"}, {3, "elbow_flex"},
  {4, "wrist_flex"},   {5, "wrist_roll"},    {6, "gripper"},
};
const uint8_t FACTORY_ID = 1;         // every new STS3215 ships as ID 1 at 1 Mbaud

const int REPLY_TIMEOUT_MS = 50;
const int SCAN_TIMEOUT_MS  = 15;      // scan pings 253 IDs: keep it short
const uint8_t MAX_ID       = 252;

using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;

// ------------------------------------------------------------------ serial port

int open_port(const char* path) {
  int fd = open(path, O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) {
    fprintf(stderr, "can't open %s: %s\n", path, strerror(errno));
    return -1;
  }
  termios t{};
  if (tcgetattr(fd, &t) != 0) {
    fprintf(stderr, "%s is not a serial port: %s\n", path, strerror(errno));
    close(fd);
    return -1;
  }
  cfmakeraw(&t);                                   // bytes in, bytes out: no line editing or echo
  t.c_cflag = (t.c_cflag & ~(CSIZE | PARENB | CSTOPB | CRTSCTS)) | CS8 | CLOCAL | CREAD;   // 8N1, no flow control
  t.c_iflag &= ~(IXON | IXOFF | IXANY);
  t.c_cc[VMIN] = 0;
  t.c_cc[VTIME] = 0;
#ifdef __APPLE__
  cfsetspeed(&t, B115200);                         // placeholder: tcsetattr needs a standard rate...
  if (tcsetattr(fd, TCSANOW, &t) != 0) { perror("tcsetattr"); close(fd); return -1; }
  speed_t speed = 1000000;                         // ...then the real one (after tcsetattr, which resets it)
  if (ioctl(fd, IOSSIOSPEED, &speed) != 0) { perror("setting 1 Mbaud"); close(fd); return -1; }
#else
  cfsetispeed(&t, B1000000);
  cfsetospeed(&t, B1000000);
  if (tcsetattr(fd, TCSANOW, &t) != 0) { perror("tcsetattr (1 Mbaud)"); close(fd); return -1; }
#endif
  tcflush(fd, TCIOFLUSH);
  return fd;
}

// Read exactly n bytes, or give up at the deadline. read() may return part of a
// packet, so keep going until all of it is here.
bool read_exact(int fd, uint8_t* buf, size_t n, Clock::time_point deadline) {
  size_t got = 0;
  while (got < n) {
    auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) return false;
    pollfd p{fd, POLLIN, 0};
    int r = poll(&p, 1, static_cast<int>(left));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    ssize_t k = read(fd, buf + got, n - got);
    if (k < 0 && (errno == EAGAIN || errno == EINTR)) continue;
    if (k <= 0) return false;
    got += static_cast<size_t>(k);
  }
  return true;
}

// ------------------------------------------------------------------ packets

uint8_t calculate_checksum(const uint8_t* packet, size_t length_without_checksum) {
  unsigned int sum = 0;
  for (size_t i = 2; i < length_without_checksum; ++i) sum += packet[i];   // skip the two 0xFF
  return static_cast<uint8_t>(~sum);
}

Bytes build_packet(uint8_t id, uint8_t instruction, const Bytes& params) {
  Bytes p = {STS_HEADER, STS_HEADER, id, static_cast<uint8_t>(params.size() + 2), instruction};
  p.insert(p.end(), params.begin(), params.end());
  p.push_back(calculate_checksum(p.data(), p.size()));
  return p;
}

struct Reply {
  uint8_t id = 0;
  uint8_t error = 0;     // status flags from the servo (0 = all fine)
  Bytes data;
  Bytes raw;
};

// One status packet: find 0xFF 0xFF, then ID, LEN and LEN more bytes; check the sum.
std::optional<Reply> receive(int fd, Clock::time_point deadline) {
  uint8_t b = 0, prev = 0;
  for (;;) {
    if (!read_exact(fd, &b, 1, deadline)) return std::nullopt;
    if (prev == STS_HEADER && b == STS_HEADER) break;
    prev = b;
  }
  uint8_t id = STS_HEADER;
  while (id == STS_HEADER) {                       // a third 0xFF is still header (ID 255 doesn't exist)
    if (!read_exact(fd, &id, 1, deadline)) return std::nullopt;
  }
  uint8_t len = 0;
  if (!read_exact(fd, &len, 1, deadline) || len < 2) return std::nullopt;
  Bytes rest(len);
  if (!read_exact(fd, rest.data(), len, deadline)) return std::nullopt;

  Reply r;
  r.raw = {STS_HEADER, STS_HEADER, id, len};
  r.raw.insert(r.raw.end(), rest.begin(), rest.end());
  if (calculate_checksum(r.raw.data(), r.raw.size() - 1) != r.raw.back()) {
    fprintf(stderr, "  (reply from ID %d failed its checksum: two servos with the same ID?)\n", id);
    return std::nullopt;
  }
  r.id = id;
  r.error = rest[0];
  r.data.assign(rest.begin() + 1, rest.end() - 1);
  return r;
}

// Send one instruction and wait for that servo's reply.
std::optional<Reply> transact(int fd, uint8_t id, uint8_t instruction, const Bytes& params,
                              int timeout_ms = REPLY_TIMEOUT_MS) {
  Bytes tx = build_packet(id, instruction, params);
  tcflush(fd, TCIFLUSH);                           // drop stale bytes so they can't pass for the reply
  if (write(fd, tx.data(), tx.size()) != static_cast<ssize_t>(tx.size())) {
    perror("write");
    return std::nullopt;
  }
  tcdrain(fd);
  if (id == STS_BROADCAST) return std::nullopt;

  auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    auto r = receive(fd, deadline);
    if (!r) return std::nullopt;
    if (r->raw == tx) continue;                    // our own packet echoed back (shared TX/RX wire): skip it
    if (r->id != id) continue;                     // somebody else's reply
    if (r->error) fprintf(stderr, "  (servo %d reports error flags 0x%02X)\n", id, r->error);
    return r;
  }
}

bool ping(int fd, uint8_t id, int timeout_ms = REPLY_TIMEOUT_MS) {
  return transact(fd, id, STS_PING, {}, timeout_ms).has_value();
}

std::optional<Bytes> read_registers(int fd, uint8_t id, uint8_t address, uint8_t count) {
  auto r = transact(fd, id, STS_READ, {address, count});
  if (!r || r->data.size() != count) return std::nullopt;
  return r->data;
}

bool write_registers(int fd, uint8_t id, uint8_t address, const Bytes& values) {
  Bytes params = {address};
  params.insert(params.end(), values.begin(), values.end());
  auto r = transact(fd, id, STS_WRITE, params);
  return r && r->error == 0;
}

// ------------------------------------------------------------------ status

int sign_magnitude(unsigned raw, int sign_bit) {            // Feetech's encoding for speed and load
  int mag = static_cast<int>(raw & ((1u << sign_bit) - 1));
  return (raw & (1u << sign_bit)) ? -mag : mag;
}

struct Status { int position; int speed; double load_pct; double volts; int temp_c; };

std::optional<Status> read_status(int fd, uint8_t id) {
  auto d = read_registers(fd, id, REG_POSITION, STATUS_BYTES);
  if (!d) return std::nullopt;
  const Bytes& b = *d;                                       // all little-endian: low byte first
  Status s;
  s.position = sign_magnitude(b[0] | (b[1] << 8), 15);       // 0..4095 = one turn, 2048 = middle
  s.speed = sign_magnitude(b[2] | (b[3] << 8), 15);          // ticks/s
  s.load_pct = sign_magnitude(b[4] | (b[5] << 8), 10) / 10.0;
  s.volts = b[6] / 10.0;
  s.temp_c = b[7];
  return s;
}

// ------------------------------------------------------------------ commands

std::vector<uint8_t> scan(int fd, bool quiet = false) {
  std::vector<uint8_t> found;
  for (int id = 0; id <= MAX_ID; ++id) {
    if (ping(fd, static_cast<uint8_t>(id), SCAN_TIMEOUT_MS)) found.push_back(static_cast<uint8_t>(id));
  }
  if (!quiet) {
    if (found.empty()) printf("No servos answered. Check the servo power supply (the USB cable doesn't\n"
                              "power them), the cable to the adapter, and the port name.\n");
    for (uint8_t id : found) {
      auto s = read_status(fd, id);
      if (s) printf("ID %3d   position %4d   %.1f V   %d C\n", id, s->position, s->volts, s->temp_c);
      else   printf("ID %3d   (answers ping, status read failed)\n", id);
    }
  }
  return found;
}

// Change one servo's ID: unlock the EEPROM, write the ID, lock it again (at the new
// ID), then check that the new ID answers and the old one doesn't.
bool set_id(int fd, uint8_t old_id, uint8_t new_id) {
  if (old_id == new_id) { printf("ID %d already\n", old_id); return true; }
  if (!ping(fd, old_id)) { fprintf(stderr, "nothing answers at ID %d\n", old_id); return false; }
  if (ping(fd, new_id)) {
    fprintf(stderr, "ID %d is already taken by another servo on the bus; disconnect it first\n", new_id);
    return false;
  }
  if (!write_registers(fd, old_id, REG_LOCK, {0})) { fprintf(stderr, "unlocking the EEPROM failed\n"); return false; }
  // The servo switches ID as it takes this write; whether the reply comes back under the
  // old or new ID differs between firmware versions, so don't trust it: check below.
  transact(fd, old_id, STS_WRITE, {REG_ID, new_id});
  std::this_thread::sleep_for(std::chrono::milliseconds(50));      // EEPROM write time
  if (!write_registers(fd, new_id, REG_LOCK, {1})) {
    fprintf(stderr, "ID write didn't take: nothing answers at the new ID %d\n", new_id);
    return false;
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  if (!ping(fd, new_id) || ping(fd, old_id)) {
    fprintf(stderr, "verification failed: run `scan` to see what's on the bus\n");
    return false;
  }
  printf("ID %d -> %d done. Power-cycle the servo and `scan` to be sure it stuck.\n", old_id, new_id);
  return true;
}

void wait_for_enter() {
  int c;
  while ((c = getchar()) != '\n' && c != EOF) {}
}

// Walk through the joints: connect one servo at a time, give it its ID.
int assign(int fd) {
  printf("Setting servo IDs. New servos are all ID %d, so ONLY ONE servo may be connected at a\n"
         "time (two with the same ID answer together and garble each other).\n\n", FACTORY_ID);
  for (const Joint& j : JOINTS) {
    for (;;) {
      printf("Connect ONLY the %s servo (ID %d) to the adapter, power on, press Enter (Ctrl-C to quit)... ",
             j.name, j.id);
      fflush(stdout);
      wait_for_enter();
      auto found = scan(fd, true);
      if (found.size() == 1) {
        if (found[0] == j.id || set_id(fd, found[0], j.id)) {
          printf("  %s is ID %d. Label it now (tape: \"%d %s\").\n\n", j.name, j.id, j.id, j.name);
          break;
        }
      } else if (found.empty()) {
        printf("  no servo answered: check the power supply and the cable, then try again\n");
      } else {
        printf("  %zu servos answered (IDs", found.size());
        for (uint8_t id : found) printf(" %d", id);
        printf("): unplug all but the %s servo\n", j.name);
      }
    }
  }
  printf("All done. Chain them all together and run `scan`: you should see IDs 1-6.\n");
  return 0;
}

int read_loop(int fd, std::vector<uint8_t> ids) {
  if (ids.empty()) for (const Joint& j : JOINTS) ids.push_back(j.id);
  printf("Reading every 0.2 s, Ctrl-C to stop. Torque isn't touched: move the joints by hand.\n");
  for (;;) {
    for (uint8_t id : ids) {
      auto s = read_status(fd, id);
      if (s) printf("[%d] %4d  %+5.1f%%  %4.1fV %2dC   ", id, s->position, s->load_pct, s->volts, s->temp_c);
      else   printf("[%d]   --                       ", id);
    }
    printf("\n");
    fflush(stdout);                                          // show it now, even when piped to a file
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
}

// ------------------------------------------------------------------ motion

const int MOVE_SPEED   = 400;     // ticks/s, about 35 deg/s: slow on purpose
const int MOVE_ACCEL   = 20;      // x100 ticks/s^2
const int WIGGLE_TICKS = 150;     // about 13 deg each way
const double LOAD_LIMIT_PCT = 50; // an unloaded servo reads ~0-15 %; more means it is pushing on something
const int CENTER = 2048;

volatile std::sig_atomic_t g_stop = 0;              // set by Ctrl-C so we can go limp before exiting
void on_sigint(int) { g_stop = 1; }

bool set_torque(int fd, uint8_t id, bool on) {
  return write_registers(fd, id, REG_TORQUE, {static_cast<uint8_t>(on ? 1 : 0)});
}

bool write_goal(int fd, uint8_t id, int position) {
  if (position < 0) position = 0;
  if (position > 4095) position = 4095;
  Bytes b = {static_cast<uint8_t>(position & 0xFF), static_cast<uint8_t>(position >> 8),
             0, 0,
             static_cast<uint8_t>(MOVE_SPEED & 0xFF), static_cast<uint8_t>(MOVE_SPEED >> 8)};
  return write_registers(fd, id, REG_GOAL, b);
}

// Go to `goal` and wait until there, printing progress. Stops (false) on Ctrl-C, a lost
// servo, a timeout, or too much load (it's pushing against something: a hard stop, the table).
bool move_to(int fd, uint8_t id, int goal) {
  if (!write_goal(fd, id, goal)) { printf("  [%d] goal write failed\n", id); return false; }
  auto deadline = Clock::now() + std::chrono::seconds(4);
  int over = 0;
  while (!g_stop) {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    auto s = read_status(fd, id);
    if (!s) { printf("  [%d] stopped answering\n", id); return false; }
    over = (s->load_pct > LOAD_LIMIT_PCT || s->load_pct < -LOAD_LIMIT_PCT) ? over + 1 : 0;
    if (over >= 3) {
      printf("  [%d] load %.0f%% at position %d: something is in the way, stopping\n", id, s->load_pct, s->position);
      return false;
    }
    if (std::abs(s->position - goal) <= 8 && s->speed == 0) {
      printf("  [%d] at %4d (goal %4d)  load %+5.1f%%  %.1f V  %d C\n",
             id, s->position, goal, s->load_pct, s->volts, s->temp_c);
      return true;
    }
    if (Clock::now() > deadline) {
      printf("  [%d] didn't reach %d (stuck at %d)\n", id, goal, s->position);
      return false;
    }
  }
  return false;
}

// Torque on without a jump: first make the goal where the servo already is.
std::optional<int> hold_here(int fd, uint8_t id) {
  auto s = read_status(fd, id);
  if (!s) { printf("[%d] not answering, skipped\n", id); return std::nullopt; }
  if (!write_registers(fd, id, REG_ACCEL, {MOVE_ACCEL}) || !write_goal(fd, id, s->position) ||
      !set_torque(fd, id, true)) {
    printf("[%d] couldn't turn torque on\n", id);
    set_torque(fd, id, false);
    return std::nullopt;
  }
  return s->position;
}

std::vector<uint8_t> default_ids(std::vector<uint8_t> ids) {
  if (ids.empty()) for (const Joint& j : JOINTS) ids.push_back(j.id);
  return ids;
}

const char* joint_name(uint8_t id) {
  for (const Joint& j : JOINTS) if (j.id == id) return j.name;
  return "?";
}

// One servo at a time: +WIGGLE, -WIGGLE, back to the start, limp again.
int wiggle(int fd, std::vector<uint8_t> ids) {
  printf("Each servo moves about %d deg each way from where it is now, then goes limp.\n"
         "If it's in the arm, hold the arm up: it drops when the torque goes off. Ctrl-C = stop + limp.\n\n",
         WIGGLE_TICKS * 360 / 4096);
  int failed = 0;
  for (uint8_t id : default_ids(ids)) {
    if (g_stop) break;
    printf("[%d] %s\n", id, joint_name(id));
    auto start = hold_here(fd, id);
    if (!start) { ++failed; continue; }
    // stay inside 0..4095: near an end, go the other way twice instead of wrapping
    int up = *start + WIGGLE_TICKS <= 4095 ? *start + WIGGLE_TICKS : *start - 2 * WIGGLE_TICKS;
    int down = *start - WIGGLE_TICKS >= 0 ? *start - WIGGLE_TICKS : *start + 2 * WIGGLE_TICKS;
    bool ok = move_to(fd, id, up) && move_to(fd, id, down) && move_to(fd, id, *start);
    set_torque(fd, id, false);
    if (!ok && !g_stop) ++failed;
  }
  if (g_stop) return 1;
  printf(failed ? "\n%d servo(s) had a problem (see above).\n" : "\nAll servos moved fine.\n", failed);
  return failed ? 1 : 0;
}

// For fitting horns BEFORE assembly: put every servo at the middle of its turn and hold it there.
int center(int fd, std::vector<uint8_t> ids) {
  printf("Moves each servo to %d (the middle) and HOLDS it there so you can fit the horn.\n"
         "Only do this with loose servos: in an assembled arm it can drive joints into each other.\n"
         "Press Enter to go, Ctrl-C to cancel... ", CENTER);
  fflush(stdout);
  wait_for_enter();
  int failed = 0;
  for (uint8_t id : default_ids(ids)) {
    if (g_stop) break;
    printf("[%d] %s\n", id, joint_name(id));
    if (!hold_here(fd, id) || !move_to(fd, id, CENTER)) { set_torque(fd, id, false); ++failed; }
  }
  if (g_stop) return 1;
  printf("\nHolding (torque on). Fit the horns, then press Enter to go limp... ");
  fflush(stdout);
  wait_for_enter();
  return failed ? 1 : 0;
}

int relax(int fd, std::vector<uint8_t> ids) {
  int failed = 0;
  for (uint8_t id : default_ids(ids)) {
    if (set_torque(fd, id, false)) printf("[%d] limp\n", id);
    else { printf("[%d] not answering\n", id); ++failed; }
  }
  return failed ? 1 : 0;
}

bool parse_id(const char* s, uint8_t& out) {
  char* end = nullptr;
  long v = strtol(s, &end, 10);
  if (!*s || *end || v < 0 || v > MAX_ID) {
    fprintf(stderr, "bad servo ID '%s' (0-%d)\n", s, MAX_ID);
    return false;
  }
  out = static_cast<uint8_t>(v);
  return true;
}

int usage() {
  fprintf(stderr,
          "usage: servo_setup <port> scan\n"
          "       servo_setup <port> assign\n"
          "       servo_setup <port> setid <old> <new>\n"
          "       servo_setup <port> read [ids...]\n"
          "       servo_setup <port> wiggle [ids...]\n"
          "       servo_setup <port> center [ids...]\n"
          "       servo_setup <port> relax [ids...]\n");
  return 2;
}

int main(int argc, char** argv) {
  if (argc < 3) return usage();
  std::string cmd = argv[2];
  int fd = open_port(argv[1]);
  if (fd < 0) return 1;

  int rc = 0;
  if (cmd == "scan") {
    rc = scan(fd).empty() ? 1 : 0;
  } else if (cmd == "assign") {
    rc = assign(fd);
  } else if (cmd == "setid") {
    uint8_t old_id, new_id;
    if (argc != 5 || !parse_id(argv[3], old_id) || !parse_id(argv[4], new_id)) rc = usage();
    else rc = set_id(fd, old_id, new_id) ? 0 : 1;
  } else if (cmd == "read" || cmd == "wiggle" || cmd == "center" || cmd == "relax") {
    std::vector<uint8_t> ids;
    for (int i = 3; i < argc; ++i) {
      uint8_t id;
      if (!parse_id(argv[i], id)) { close(fd); return 2; }
      ids.push_back(id);
    }
    if (cmd == "read") rc = read_loop(fd, ids);
    else {
      // Ctrl-C sets g_stop instead of killing us mid-move, so we still go limp at the end.
      // No SA_RESTART: a waiting getchar() returns at once instead of blocking on.
      struct sigaction sa {};
      sa.sa_handler = on_sigint;
      sigaction(SIGINT, &sa, nullptr);
    }
    if (cmd == "wiggle") rc = wiggle(fd, ids);
    else if (cmd == "center") rc = center(fd, ids);
    else if (cmd == "relax") rc = relax(fd, ids);
    if (cmd == "wiggle" || cmd == "center") {
      if (g_stop) printf("\nStopped.\n");
      relax(fd, ids);                               // never leave a servo holding after we exit
    }
  } else {
    rc = usage();
  }
  close(fd);
  return rc;
}
