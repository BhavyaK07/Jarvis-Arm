"""Hand the held object to the user ("give me the red cube")."""
from __future__ import annotations

from . import manipulation
from .context import SkillContext
from .registry import SkillRegistry, SkillResult


def register(reg: SkillRegistry) -> None:
    @reg.register("handover",
                  "Give the held object to the user: hold it out at the handover spot and let go when "
                  "they say 'got it' or pull it. Use after pick when the user asks to be given something.")
    def handover(ctx: SkillContext, _args) -> SkillResult:
        held = ctx.scene.held()
        if held is None:
            return SkillResult(False, "not holding anything to hand over; pick something first")
        if ctx.simulated:   # mock mode: no arm geometry, just the conversation
            ans = ctx.ask_user(f"Here's the {held.label}. Say 'got it' when you have it.")
            if ans is None or manipulation.handover_reply(ans) == "wait":
                return SkillResult(False, f"nobody took the {held.label}; still holding it")
            if manipulation.handover_reply(ans) == "other":
                return SkillResult(False, f"still holding the {held.label}: the user said '{ans}' instead of "
                                          f"taking it", {"user_said": ans})
            ctx.sim_world.held = None
            ctx.scene.set_status(held.id, "given")
            return SkillResult(True, f"handed over {held.id} ({held.label})")
        return manipulation.handover(ctx, held)
