"""Servo setup tool for the STS3215 servos: scan the bus, set IDs, check health, sweep.

YOU write this file. Each TODO says what the function must do; the hints say how
to think about it, not the code. Work top to bottom: Part 1 needs no hardware, and
Parts 2-3 are tested against a fake servo in tests/test_servo_setup.py.

Check your work:   .venv/bin/python -m pytest tests/test_servo_setup.py -v
                   (a test is SKIPPED until you replace its NotImplementedError)
Run it for real:   .venv/bin/python tools/servo_setup.py scan --port /dev/cu.usbmodemXXXX
                   (find the port with: ls /dev/cu.usbmodem*)
Install the servo library first:   .venv/bin/pip install -e '.[hw]'

SAFETY
  - 12 V supply ON for the servos; USB alone only powers the adapter.
  - Set IDs with exactly ONE servo plugged in.
  - Never write ADDR_BAUD_RATE (6). A wrong baud rate makes the servo go silent.
  - Sweep only with nothing attached to the horn (before assembly).
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

# ---------------------------------------------------------------- reference data
# Packet bytes and instructions (Feetech protocol, same shape as Dynamixel v1).
HEADER = bytes([0xFF, 0xFF])
INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03

BROADCAST_ID = 0xFE          # 254: every servo listens, none replies. Don't scan it.
FACTORY_ID = 1               # every new servo ships as ID 1

# STS3215 control table. EEPROM survives power-off; RAM does not.
ADDR_MODEL = 3               # 2 bytes, EEPROM, read-only
ADDR_ID = 5                  # 1 byte, EEPROM
ADDR_BAUD_RATE = 6           # 1 byte, EEPROM   <- never write this
ADDR_TORQUE_ENABLE = 40      # 1 byte, RAM      1 = hold position, 0 = limp
ADDR_ACCEL = 41              # 1 byte, RAM
ADDR_GOAL_POSITION = 42      # 2 bytes, RAM     0..4095
ADDR_GOAL_SPEED = 46         # 2 bytes, RAM     ticks/s
ADDR_LOCK = 55               # 1 byte, RAM      0 = EEPROM unlocked, 1 = locked
ADDR_PRESENT_POSITION = 56   # 2 bytes, RAM     0..4095
ADDR_PRESENT_LOAD = 60       # 2 bytes, RAM     sign-magnitude, sign = bit 10, units 0.1 %
ADDR_PRESENT_VOLTAGE = 62    # 1 byte, RAM      units of 0.1 V
ADDR_PRESENT_TEMP = 63       # 1 byte, RAM      deg C

TICKS_PER_REV = 4096         # 1 tick = 360/4096 = 0.088 deg

# Health limits for the 12 V STS3215
MIN_VOLTS, MAX_VOLTS = 10.5, 13.0
MAX_TEMP_C = 50


class BusError(RuntimeError):
    """No reply, a garbled reply, or the servo reported an error."""


# ============================================================ PART 1: no hardware
def checksum(body: bytes) -> int:
    """TODO: the checksum byte for a packet.

    `body` is everything between the header and the checksum: ID, LENGTH,
    INSTRUCTION, PARAMS. The checksum is the sum of those bytes, with every bit
    flipped, keeping only the lowest 8 bits.

    Hints: sum() works on bytes. Python's ~ flips bits but gives a NEGATIVE number
    for ints; `& 0xFF` keeps the low 8 bits and makes it positive again.
    Check by hand: body 01 02 01 -> 0xFB.
    """
    raise NotImplementedError


def make_packet(servo_id: int, instruction: int, params: list[int] | bytes = ()) -> bytes:
    """TODO: build a full instruction packet.

        FF FF  ID  LENGTH  INSTRUCTION  PARAMS...  CHECKSUM

    LENGTH counts the params plus 2 (for INSTRUCTION and CHECKSUM).
    Use checksum() for the last byte. Return a `bytes` object.

    Validate first: raise ValueError if servo_id is outside 0..254 or any param
    is outside 0..255 (a byte can't hold it).
    """
    raise NotImplementedError


def split_word(value: int) -> list[int]:
    """TODO: a 2-byte value -> [low byte, high byte] (little-endian).

    Example: 2048 = 0x0800 -> [0x00, 0x08]. Hints: & 0xFF and >> 8.
    You need this to write positions and speeds into packets.
    """
    raise NotImplementedError


def decode_sign_magnitude(raw: int, sign_bit: int) -> int:
    """TODO: decode Feetech's signed values (load, speed).

    The bit at `sign_bit` is the sign (1 = negative); the bits BELOW it are the
    size. This is NOT two's complement. With sign_bit=10:
        5               -> 5
        (1 << 10) | 5   -> -5
    Hint: a mask of the low bits is (1 << sign_bit) - 1.
    """
    raise NotImplementedError


# ============================================================ PART 2: the bus
class Bus:
    """The real bus: a thin wrapper around scservo_sdk (pip package feetech-servo-sdk).

    Every other function talks to the bus ONLY through ping / read / write, so the
    tests can swap in a FakeBus with the same three methods.

    Read the library before you start: in .venv, open
    scservo_sdk/protocol_packet_handler.py and find ping, read1ByteTxRx,
    read2ByteTxRx, write1ByteTxRx, write2ByteTxRx. Each returns a COMM result
    (scs.COMM_SUCCESS when the exchange worked) and a servo ERROR byte (0 = fine).
    jarvis_arm/drivers/servo_bus.py does the same thing; compare your version.
    """

    def __init__(self, port: str, baudrate: int = 1_000_000):
        self.port_name, self.baudrate = port, baudrate
        self.scs = self.port = self.pkt = None

    def open(self) -> None:
        """TODO: import scservo_sdk as scs, make a PortHandler(port) and a
        PacketHandler(0) (0 = STS byte order, little-endian), open the port and
        set the baud rate. Raise BusError if either step returns False."""
        raise NotImplementedError

    def close(self) -> None:
        if self.port is not None:
            self.port.closePort()
            self.port = None

    def _check(self, comm: int, err: int, what: str) -> None:
        """TODO: raise BusError unless comm == COMM_SUCCESS and err == 0.
        Put a readable reason in the message: self.pkt.getTxRxResult(comm) and
        self.pkt.getRxPacketError(err) turn the codes into text."""
        raise NotImplementedError

    def ping(self, servo_id: int) -> bool:
        """TODO: True if the servo answered cleanly, False if nobody did.
        Hint: self.pkt.ping returns (model_number, comm, err)."""
        raise NotImplementedError

    def read(self, servo_id: int, addr: int, size: int) -> int:
        """TODO: read a 1- or 2-byte value. size must be 1 or 2 (ValueError
        otherwise). Use _check so a failed read raises BusError."""
        raise NotImplementedError

    def write(self, servo_id: int, addr: int, size: int, value: int) -> None:
        """TODO: write a 1- or 2-byte value, with _check.

        Add a guard: refuse (ValueError) to write ADDR_BAUD_RATE. A tool that can't
        brick a servo is better than a careful user."""
        raise NotImplementedError

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()


# ============================================================ PART 3: the tool
def scan(bus, ids=range(0, 254)) -> list[int]:
    """TODO: ping each id and return the ones that answered, in order.

    Two servos with the SAME id both answer at once and garble the reply, which
    looks like a BusError from bus.ping. Don't crash on it: collect those ids
    and raise one BusError at the end naming them ("ids 1 answered garbled:
    two servos share an id? Unplug all but one.").
    """
    raise NotImplementedError


def set_id(bus, new_id: int) -> int:
    """TODO: give the ONLY servo on the bus a new id, permanently. Return the old id.

    Steps, and why:
      1. Check 1 <= new_id <= 253 (ValueError otherwise).
      2. scan(). Refuse (BusError) unless exactly ONE servo answered; with two
         plugged in you'd rename both.
      3. If it already has new_id, there's nothing to do: return.
      4. Unlock the EEPROM: write 0 to ADDR_LOCK.
      5. Write new_id to ADDR_ID. From this moment the servo answers ONLY to new_id.
      6. Lock again: write 1 to ADDR_LOCK, addressed to... which id now?
      7. Ping new_id to confirm (BusError if it doesn't answer).

    The classic bug: skip step 4 and the write still "works", but the id quietly
    reverts at the next power-off. The test with power_cycle() catches that.
    """
    raise NotImplementedError


@dataclass
class Health:
    servo_id: int
    position: int       # ticks
    volts: float
    temp_c: float
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def health(bus, servo_id: int) -> Health:
    """TODO: read position, voltage and temperature, and list any problems.

    Remember the units (see the control table above): voltage comes back in 0.1 V,
    so 120 means 12.0 V. Add a plain-English problem for each limit broken, e.g.
    "voltage 7.4 V: is the 12 V supply on?" or "temperature 61 C".
    """
    raise NotImplementedError


@dataclass
class SweepResult:
    servo_id: int
    max_error_ticks: int     # worst |goal - reached position|
    max_load_pct: float      # worst |load|, in %
    ok: bool


def sweep(bus, servo_id: int, amplitude: int = 200, speed: int = 400,
          settle_s: float = 1.0, max_error: int = 15, max_load: float = 30.0) -> SweepResult:
    """TODO: a gentle move test. NOTHING may be attached to the horn.

      1. Read where it is now: that's `start`.
      2. Torque on.
      3. For each goal in (start + amplitude, start - amplitude, start):
         write the speed and the goal, wait settle_s, then read the position and
         the load. Track the worst error and the worst |load|.
         (Load: read 2 bytes, decode_sign_magnitude with sign bit 10, then /10 for %.)
      4. ALWAYS turn torque off at the end, even if something raised.
         Which Python construct guarantees that?
      5. ok = worst error <= max_error and worst load <= max_load.

    Keep every goal inside 0..4095 (clamp it). Why might start + amplitude
    go past 4095?
    """
    raise NotImplementedError


# ============================================================ command line (done for you)
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", required=True, help="e.g. /dev/cu.usbmodem5A7A0573421")
    ap.add_argument("--baud", type=int, default=1_000_000)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scan", help="list the ids on the bus")
    p = sub.add_parser("set-id", help="renumber the ONLY servo plugged in")
    p.add_argument("new_id", type=int)
    sub.add_parser("health", help="voltage / temperature / position of every servo")
    p = sub.add_parser("sweep", help="gentle +-amplitude move test of one servo")
    p.add_argument("servo_id", type=int)
    p.add_argument("--amplitude", type=int, default=200)
    a = ap.parse_args(argv)

    with Bus(a.port, a.baud) as bus:
        if a.cmd == "scan":
            ids = scan(bus)
            print(f"found {len(ids)} servo(s): {ids}" if ids else "no servos answered: 12 V on? right port?")
        elif a.cmd == "set-id":
            old = set_id(bus, a.new_id)
            print(f"id {old} -> {a.new_id}. Power-cycle, scan again, then label this servo {a.new_id}.")
        elif a.cmd == "health":
            for i in scan(bus):
                h = health(bus, i)
                status = "OK" if h.ok else "; ".join(h.problems)
                print(f"id {i}: pos {h.position}  {h.volts:.1f} V  {h.temp_c:.0f} C  {status}")
        elif a.cmd == "sweep":
            r = sweep(bus, a.servo_id, a.amplitude)
            print(f"id {r.servo_id}: worst error {r.max_error_ticks} ticks, "
                  f"worst load {r.max_load_pct:.1f} %  -> {'OK' if r.ok else 'CHECK THIS SERVO'}")
    return 0


if __name__ == "__main__":
    time.sleep(0)   # (keeps `time` used until you write sweep)
    sys.exit(main())
