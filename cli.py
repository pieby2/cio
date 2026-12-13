"""Interactive CLI runner for the Talent Market Scout Agent (supports HITL resume)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid
from langgraph.types import Command

from src.graph import scout_graph
from src.state import build_initial_state


def run_interactive(
    request_text: str,
    user_id: str = "cli_user",
    currency: str | None = None,
    confirm_plan: bool = False,
    output_dir: str | None = None,
) -> dict:
    """Execute the Talent Market Scout graph interactively in the terminal."""
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    run_config = {"configurable": {"thread_id": thread_id}}

    initial_state = build_initial_state(
        raw_request=request_text,
        user_id=user_id,
        preferred_currency=currency,
        require_plan_confirmation=confirm_plan,
    )

    print(f"\n[Thread: {thread_id} | User: {user_id}] Starting Talent Market Scout...")
    result = scout_graph.invoke(initial_state, config=run_config)

    transcript: list[dict] = []

    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_obj = result["__interrupt__"][0]
        payload = getattr(interrupt_obj, "value", interrupt_obj)
        itype = payload.get("type", "clarification")

        if itype == "clarification":
            print("\n--- CLARIFICATION NEEDED ---")
            if payload.get("reason"):
                print(f"Reason: {payload['reason']}")
            questions = payload.get("questions") or []
            for idx, q in enumerate(questions, start=1):
                print(f"  {idx}. {q}")
            answer = input("\nYour answer: ").strip()
            transcript.append({"type": "clarification", "questions": questions, "answer": answer})
            result = scout_graph.invoke(Command(resume=answer), config=run_config)
        elif itype == "plan_confirmation":
            plan = payload.get("search_plan") or {}
            print("\n--- CONFIRM SEARCH PLAN ---")
            print(json.dumps(plan, indent=2))
            resp = input("\nPress Enter to approve, or type revised title_variants (comma-separated): ").strip()
            if resp:
                resume_val = {"title_variants": [t.strip() for t in resp.split(",") if t.strip()]}
            else:
                resume_val = {"approved": True}
            transcript.append({"type": "plan_confirmation", "plan": plan, "decision": resume_val})
            result = scout_graph.invoke(Command(resume=resume_val), config=run_config)
        else:
            resp = input(f"\nInterrupt ({itype}): {payload}\nResponse: ").strip()
            result = scout_graph.invoke(Command(resume=resp), config=run_config)

    print("\n" + "=" * 72)
    print(result.get("market_brief_md", "No Markdown brief generated."))
    print("=" * 72)

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.md").write_text(result.get("market_brief_md", ""), encoding="utf-8")
        (out_path / "brief.json").write_text(
            json.dumps(result.get("market_brief_json", {}), indent=2), encoding="utf-8"
        )
        (out_path / "transcript.json").write_text(
            json.dumps(
                {
                    "raw_request": request_text,
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "interrupt_transcript": transcript,
                    "aggregated_metrics": result.get("aggregated_metrics", {}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved artifacts to {out_path.resolve()}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", nargs="?", help="Hiring request (e.g., 'Data Analyst, Bangalore')")
    parser.add_argument("--user-id", default="cli_user", help="User ID for Store preference memory")
    parser.add_argument("--currency", default=None, help="Preferred output currency (e.g., USD, INR)")
    parser.add_argument(
        "--confirm-plan",
        action="store_true",
        help="Enable optional second HITL pause to approve/edit SearchPlan before fetching",
    )
    parser.add_argument("--output-dir", default=None, help="Optional directory to save brief.json, brief.md, transcript.json")
    args = parser.parse_args()

    req = args.request or input("Enter hiring request (e.g., 'Engineer, Texas'): ").strip()
    if not req:
        print("No hiring request provided. Exiting.")
        return

    run_interactive(
        request_text=req,
        user_id=args.user_id,
        currency=args.currency,
        confirm_plan=args.confirm_plan,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
