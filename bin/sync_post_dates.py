#!/usr/bin/env python3
"""Synchronize `date` and `last_modified_at` frontmatter for site-local blog posts from git history.

Posts synced from pLLM (`pllm_synced: true`) are skipped because `bin/sync_pllm.py`
derives their dates directly from the pLLM repository's git history.
"""

import argparse
import datetime
import pathlib
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

CST = datetime.timezone(datetime.timedelta(hours=8))
DATE_ATTR_RE = re.compile(r'\s+data-(?:published|updated)="[^"]*"')


def run_git(cwd: pathlib.Path, args: List[str]) -> str:
    """Run a git command in `cwd` and return stdout, or empty string on failure."""
    res = subprocess.run(
        ["git", "-C", str(cwd)] + args,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout if res.returncode == 0 else ""


def split_frontmatter(text: str) -> Optional[Tuple[str, str, str]]:
    """Return `(raw_frontmatter, separator_and_body, body)` or `None` if no YAML frontmatter."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end == -1:
        return None
    raw_fm = text[4:end]
    rest = text[end + 5 :]
    return raw_fm, "\n---\n" + rest, rest


def parse_frontmatter_scalars(raw_fm: str) -> Dict[str, str]:
    """Extract top-level scalar key-value pairs from raw YAML frontmatter."""
    meta: Dict[str, str] = {}
    for line in raw_fm.splitlines():
        if ":" in line and not line.startswith((" ", "\t", "-")):
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip().strip('"').strip("'")
    return meta


def normalize_body(body: str) -> str:
    """Normalize a post body so frontmatter and date-attribute updates do not alter equality."""
    cleaned = DATE_ATTR_RE.sub("", body)
    return cleaned.replace("\r\n", "\n").strip()


def resolve_redirect_timestamps(site_dir: pathlib.Path, target_rel: str) -> Optional[Tuple[int, int]]:
    """Return `(published_ts, updated_ts)` from git history of a local redirect target directory."""
    out = run_git(site_dir, ["log", "--format=%at", "--", target_rel]).strip()
    timestamps = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
    if not timestamps:
        return None
    return timestamps[-1], timestamps[0]


def parse_commit_history(log_output: str) -> List[Tuple[str, int, str]]:
    """Parse `git log --follow --name-only --format=COMMIT:%H|%at` into `(hash, ts, path)` tuples."""
    commits: List[Tuple[str, int, str]] = []
    current_hash: Optional[str] = None
    current_ts: Optional[int] = None
    for raw_line in log_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("COMMIT:"):
            payload = line[len("COMMIT:") :]
            commit_hash, ts_str = payload.split("|", 1)
            current_hash = commit_hash.strip()
            current_ts = int(ts_str.strip())
        elif current_hash is not None and current_ts is not None:
            commits.append((current_hash, current_ts, line))
            current_hash = None
            current_ts = None
    return commits


def resolve_post_timestamps(site_dir: pathlib.Path, post_path: pathlib.Path, meta: Dict[str, str], body: str) -> Optional[Tuple[int, int]]:
    """Determine `(published_ts, updated_ts)` for a site-local post from git commit history."""
    redirect = meta.get("redirect", "")
    if redirect.startswith("/") and not body.strip():
        target_rel = redirect.strip("/")
        if target_rel and (site_dir / target_rel).exists():
            return resolve_redirect_timestamps(site_dir, target_rel)

    rel_posix = post_path.relative_to(site_dir).as_posix()
    log_out = run_git(site_dir, ["log", "--follow", "--name-only", "--format=COMMIT:%H|%at", "--", rel_posix])
    commits = parse_commit_history(log_out)
    if not commits:
        return None

    published_ts = commits[-1][1]
    updated_ts = published_ts
    prev_norm: Optional[str] = None

    for commit_hash, ts_int, path_at_commit in reversed(commits):
        blob = run_git(site_dir, ["show", "{}:{}".format(commit_hash, path_at_commit)])
        if not blob:
            continue
        parsed = split_frontmatter(blob)
        blob_body = parsed[2] if parsed is not None else blob
        norm = normalize_body(blob_body)
        if prev_norm is None or norm != prev_norm:
            updated_ts = ts_int
            prev_norm = norm

    if updated_ts < published_ts:
        updated_ts = published_ts
    return published_ts, updated_ts


def update_frontmatter_dates(raw_fm: str, date_str: str, mod_str: str) -> str:
    """Update `date:` and `last_modified_at:` in-place while preserving all other frontmatter lines."""
    lines = raw_fm.splitlines()
    new_lines: List[str] = []
    has_date = False
    has_mod = False

    for line in lines:
        if line.startswith("date:"):
            new_lines.append("date: {}".format(date_str))
            has_date = True
        elif line.startswith("last_modified_at:"):
            new_lines.append("last_modified_at: {}".format(mod_str))
            has_mod = True
        else:
            new_lines.append(line)

    if not has_date:
        new_lines.append("date: {}".format(date_str))

    if not has_mod:
        inserted: List[str] = []
        done = False
        for line in new_lines:
            inserted.append(line)
            if not done and line.startswith("date:"):
                inserted.append("last_modified_at: {}".format(mod_str))
                done = True
        new_lines = inserted

    return "\n".join(new_lines)


def format_cst(ts_int: int) -> str:
    """Format a Unix timestamp as `YYYY-MM-DD HH:MM:SS +0800`."""
    return datetime.datetime.fromtimestamp(ts_int, tz=CST).strftime("%Y-%m-%d %H:%M:%S +0800")


def load_published_date_overrides(site_dir: pathlib.Path) -> Dict[str, datetime.datetime]:
    """Load optional manual initial published dates from `_data/post_published_dates.yml`."""
    override_path = site_dir / "_data" / "post_published_dates.yml"
    overrides: Dict[str, datetime.datetime] = {}
    if not override_path.is_file():
        return overrides
    for raw_line in override_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        val_part = rest.strip()
        if val_part.startswith('"'):
            end_q = val_part.find('"', 1)
            raw_val = val_part[1:end_q] if end_q != -1 else val_part.strip('"')
        elif val_part.startswith("'"):
            end_q = val_part.find("'", 1)
            raw_val = val_part[1:end_q] if end_q != -1 else val_part.strip("'")
        else:
            raw_val = val_part.split("#", 1)[0].strip()
        if not key or not raw_val:
            continue
        if re.match(r"^\d{4}-\d{2}-\d{2}$", raw_val):
            dt = datetime.datetime.strptime(raw_val, "%Y-%m-%d").replace(hour=12, minute=0, second=0, tzinfo=CST)
        else:
            dt = datetime.datetime.strptime(raw_val, "%Y-%m-%d %H:%M:%S %z").astimezone(CST)
        overrides[key] = dt
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1],
        help="Root directory of LinesHogan.github.io",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify whether all site-local posts already match git commit dates without modifying files",
    )
    args = parser.parse_args()

    site_dir = args.site_dir.resolve()
    posts_dir = site_dir / "_posts"
    if not posts_dir.is_dir():
        raise SystemExit("Error: {} does not contain _posts/".format(site_dir))

    if run_git(site_dir, ["rev-parse", "--is-shallow-repository"]).strip() == "true":
        print("Warning: site repository is shallow; commit dates may be truncated.", file=sys.stderr)

    pub_overrides = load_published_date_overrides(site_dir)
    changed: List[str] = []
    checked = 0

    for post_path in sorted(posts_dir.glob("*.md")):
        raw_text = post_path.read_text(encoding="utf-8")
        parsed = split_frontmatter(raw_text)
        if parsed is None:
            continue
        raw_fm, rest_with_sep, body = parsed
        meta = parse_frontmatter_scalars(raw_fm)
        if meta.get("pllm_synced", "").lower() == "true":
            continue

        resolved = resolve_post_timestamps(site_dir, post_path, meta, body)
        if resolved is None:
            continue

        checked += 1
        pub_ts, mod_ts = resolved
        slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", post_path.stem)
        if slug in pub_overrides:
            pub_ts = int(pub_overrides[slug].timestamp())
            if mod_ts < pub_ts:
                mod_ts = pub_ts
        pub_str = format_cst(pub_ts)
        mod_str = format_cst(mod_ts)
        updated_fm = update_frontmatter_dates(raw_fm, pub_str, mod_str)
        updated_text = "---\n" + updated_fm + rest_with_sep

        if updated_text != raw_text:
            changed.append(post_path.name)
            if not args.check:
                post_path.write_text(updated_text, encoding="utf-8")
            print(
                "{}: {} -> published {}, updated {}".format(
                    "Needs update" if args.check else "Updated",
                    post_path.name,
                    pub_str[:10],
                    mod_str[:10],
                )
            )

    if args.check:
        if changed:
            print("Date check failed: {} post(s) out of sync.".format(len(changed)), file=sys.stderr)
            return 1
        print("All {} site-local post(s) match git commit history.".format(checked))
        return 0

    print("Processed {} site-local post(s); updated {} file(s).".format(checked, len(changed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
