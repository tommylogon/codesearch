"""Report indexing gaps to the local CodeSearch Taskweave project."""

from pathlib import Path


def add_gap(gaps: dict, rel: str, cause: str) -> None:
    extension = Path(rel).suffix.lower() or "(no extension)"
    gap = gaps.setdefault(f"{extension}: {cause}", {"count": 0, "samples": []})
    gap["count"] += 1
    if len(gap["samples"]) < 5:
        gap["samples"].append(rel)


def report(gaps: dict, project: str = "codesearch") -> list[dict]:
    if not gaps:
        return []
    from taskweave import service

    ctx = service.resolve_project(project)
    with service._claim_lock(ctx.tasks_dir):
        return _report_locked(gaps, project, service)


def _report_locked(gaps: dict, project: str, service) -> list[dict]:
    results = []
    for key, evidence in sorted(gaps.items()):
        title = f"Indexing gap for {key}"
        existing = service.list_tasks(project=project, query=title, include_terminal=True)
        if any(task["title"] == title for task in existing["tasks"]):
            continue
        result = service.create_task(
            title, project=project, kind="task", area="indexing-parsers",
            tags=["parser-gap"], what=f"Handle the indexing gap for {key}.",
            why=f"Indexing found {evidence['count']} affected file(s).",
            how="Inspect the sample files and implement format support or improve error handling.",
            verify="Index a representative fixture and verify searchable content.",
            acceptance=["Representative fixtures index with the expected output."],
            files=evidence["samples"],
            custom_sections={"predicted_outcome": "Searchable content or an actionable diagnostic.",
                             "observed_outcome": f"Indexing reported {evidence['count']} affected file(s).",
                             "provenance": "CodeSearch indexing diagnostics"},
            check_similar=False,
        )
        if not result.get("created"):
            raise ValueError(f"{title}: {result.get('errors') or 'task creation failed'}")
        results.append(result)
    return results
