"""Entry point for AoE2 LLM Agent."""

import argparse
import asyncio
import sys
from typing import get_args

import structlog

from .config import KEY_ENV, TYPESAFE_KEY_ENV, WireName, config
from .decision_log import DecisionLog, log_of_run
from .game_loop import game_loop
from .logging_setup import configure_logging
from .providers import ExecutorProvider
from .providers.policy import PolicyAdvisor
from .providers.wire_factory import make_wire

# Console only until main() adds the run file.
configure_logging()

log = structlog.stdlib.get_logger()


class _AgentArgs(argparse.Namespace):
    wire: WireName | None
    iterations: int | None
    overlay: bool


def _make_policy_advisor() -> PolicyAdvisor:
    """Build the required dynamic policy at the process boundary."""
    from .providers.typesafe_policy import TypeSafePolicyAdvisor

    return TypeSafePolicyAdvisor(
        api_key=config.typesafe_api_key,
        model=config.typesafe_model,
        timeout_seconds=config.policy_timeout,
    )


async def main_async(args: _AgentArgs, decisions: DecisionLog | None = None) -> None:
    """Play one game; each decision goes to `decisions` when it is given."""
    if not config.llm_api_key:
        log.error("missing_api_key", message=f"Set {KEY_ENV}")
        sys.exit(1)
    if not config.typesafe_api_key.strip():
        log.error("missing_api_key", message=f"Set {TYPESAFE_KEY_ENV}")
        sys.exit(1)

    wire_name: WireName = args.wire or config.llm_wire
    provider = ExecutorProvider(
        wire=make_wire(
            wire_name,
            model=config.model,
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
        )
    )
    log.info("provider_created", wire=wire_name, model=config.model)

    log.info(
        "starting_game_loop",
        perceive_interval=config.perceive_interval,
        policy_timeout=config.policy_timeout,
    )
    await game_loop(
        provider,
        max_iterations=args.iterations,
        use_overlay=args.overlay,
        policy_advisor=_make_policy_advisor(),
        decisions=decisions,
    )


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AoE2 LLM Agent - Play Age of Empires 2 using vision LLM"
    )
    parser.add_argument(
        "--wire",
        type=str,
        default=None,
        choices=list(get_args(WireName)),
        help=(
            "Adapter serving the model (default: AOE2_LLM_WIRE, else openai). "
            "Adapter only — the models still follow AOE2_LLM_WIRE."
        ),
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Maximum perception frames, NOT LLM turns (default: unlimited). "
        "Use the game runner's --time-budget to bound a real game.",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Show live YOLO detection overlay on game window",
    )

    args = parser.parse_args(namespace=_AgentArgs())
    run_file = configure_logging(config.log_dir)
    log.info("run_log_file", path=str(run_file))
    decisions = None if run_file is None else log_of_run(run_file)

    try:
        asyncio.run(main_async(args, decisions))
    except KeyboardInterrupt:
        log.info("agent_stopped")


if __name__ == "__main__":
    main()
