"""List the REM bouts that were NOT entered from the intermediate state (IS).

Normally a rat goes NREM -> intermediate (IS, code 4) -> REM (code 5).
This script reads one stored scoring from a session NWB, finds every REM bout,
and reports the state that came right before it. Bouts whose previous state
is not IS are printed, so you can check them in the scorer.

The NWB is only opened read-only; nothing is written.

Usage:
    python rem_entries.py <session.nwb or session folder> [--scorer NAME]
    python rem_entries.py <...> --all        # also list the REM bouts that came from IS
"""
import argparse
from pathlib import Path

import sleep_nwb_store as store

REM = 5
INTERMEDIATE = 4
NONE = 0   # unscored bins


def find_rem_bouts(states, timestamps):
    """Return one dict per REM bout with its start/end time and previous state."""
    runs = list(store._runs(states))      # (start_bin, end_bin_exclusive, code)
    # Width of one bin, so a bout ends at the END of its last bin, not its start.
    bin_s = float(timestamps[1] - timestamps[0]) if len(timestamps) > 1 else 1.0
    bouts = []
    for i, (start, end, code) in enumerate(runs):
        if code != REM:
            continue

        # The run directly before this REM bout (None if REM starts the recording).
        before = runs[i - 1][2] if i > 0 else None

        # If that run is unscored ("none"), also look further back for the
        # last real state, because a gap of unscored bins hides the true entry.
        before_scored = None
        for j in range(i - 1, -1, -1):
            if runs[j][2] != NONE:
                before_scored = runs[j][2]
                break

        bouts.append({
            "start_s": float(timestamps[start]),
            "end_s": float(timestamps[end - 1]) + bin_s,
            "duration_s": float(timestamps[end - 1] - timestamps[start]) + bin_s,
            "before": before,
            "before_scored": before_scored,
        })
    return bouts


def state_name(code):
    if code is None:
        return "(start of recording)"
    return store.STATE_NAMES.get(code, str(code))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="session NWB file, or the session folder that holds it")
    parser.add_argument("--scorer", default=None, help="whose scoring to read (default: newest)")
    parser.add_argument("--all", action="store_true", help="also list REM bouts that came from IS")
    args = parser.parse_args()

    # Accept a folder as well as the .nwb itself.
    nwb_path = Path(args.path)
    if nwb_path.is_dir():
        nwb_path = store.find_session_nwb(nwb_path)
    if nwb_path is None or not Path(nwb_path).is_file():
        raise SystemExit(f"No session NWB found at {args.path}")

    states, timestamps, meta = store.read_scoring(nwb_path, scorer=args.scorer)
    if states is None:
        raise SystemExit(f"No scoring stored in {nwb_path}")

    print(f"File:    {nwb_path}")
    print(f"Scoring: {meta.get('name')}  (scorer: {meta.get('scorer')}, date: {meta.get('date')})")

    bouts = find_rem_bouts(states, timestamps)
    not_from_is = [b for b in bouts if b["before"] != INTERMEDIATE]
    print(f"REM bouts: {len(bouts)}   not entered from IS: {len(not_from_is)}\n")

    shown = bouts if args.all else not_from_is
    if not shown:
        print("Every REM bout was entered from IS.")
        return

    print(f"{'#':>3}  {'start (s)':>10}  {'end (s)':>10}  {'dur (s)':>8}  previous state")
    for n, b in enumerate(shown, 1):
        prev = state_name(b["before"])
        # Show the real state behind an unscored gap, e.g. "none (NREM before the gap)".
        if b["before"] == NONE and b["before_scored"] is not None:
            prev += f" ({state_name(b['before_scored'])} before the gap)"
        print(f"{n:>3}  {b['start_s']:>10.1f}  {b['end_s']:>10.1f}  {b['duration_s']:>8.1f}  {prev}")


if __name__ == "__main__":
    main()
