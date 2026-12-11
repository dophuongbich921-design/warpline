"""Tests for Warpline live HTTP server API, Studio HTML, report generation & CLI."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from warpline import Verdict, WarplineEngine
from warpline.cli import main as cli_main
from warpline.ui import create_studio_handler, generate_postmortem_markdown, render_studio_html
from warpline.ui.server import ThreadedHTTPServer


def test_http_studio_api_and_cli(tmp_path: Path, capsys):
    repo = tmp_path / "studio_repo"
    repo.mkdir()
    (repo / "k.py").write_text("A = 1\n")

    assert cli_main(["--repo", str(repo), "init", "--name", "Studio Demo", "--goal", "Faster kernel"]) == 0

    eng = WarplineEngine(repo)
    n0 = eng.start_iteration("Base", "Measure", "Base")
    eng.snapshot_code(n0.iter_id)
    eng.record_verification(n0.iter_id, True, "ok")
    eng.record_benchmark(n0.iter_id, {"geo_bw_gbps": 200.0, "shapes": [{"shape": "1024x4096", "median_us": 50.0, "eff_bw_gbps": 200.0}]})
    eng.finish_iteration(n0.iter_id, Verdict.BASELINE, "base", "base=200")

    n1 = eng.start_iteration("Opt", "Fuse", "Fuse ops")
    (repo / "k.py").write_text("A = 2\n")
    eng.snapshot_code(n1.iter_id)
    eng.record_verification(n1.iter_id, True, "ok")
    eng.record_benchmark(n1.iter_id, {"geo_bw_gbps": 500.0, "shapes": [{"shape": "1024x4096", "median_us": 20.0, "eff_bw_gbps": 500.0}]})
    eng.finish_iteration(n1.iter_id, Verdict.KEEP, "2.5x", "fused=500")

    # Spin up live Studio HTTP server on ephemeral port
    server = ThreadedHTTPServer(("127.0.0.1", 0), create_studio_handler(eng))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base_url}/").read().decode("utf-8")
        assert "WARPLINE" in html

        state = json.loads(urllib.request.urlopen(f"{base_url}/api/state").read().decode("utf-8"))
        assert state["state"]["best_id"] == "iter-001"

        cmp = json.loads(urllib.request.urlopen(f"{base_url}/api/compare?a=iter-000&b=iter-001").read().decode("utf-8"))
        assert cmp["overall_ratio"] == 2.5
        assert "A = 2" in cmp["diff_text"]

        # Inject a human steering hint via POST /api/hints
        req = urllib.request.Request(
            f"{base_url}/api/hints",
            data=json.dumps({"text": "Try float4 vector loads", "action": "hint"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        posted = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert posted["text"] == "Try float4 vector loads"

        # Verify hint immediately shows up in state & memory
        state2 = json.loads(urllib.request.urlopen(f"{base_url}/api/state").read().decode("utf-8"))
        assert len(state2["hints"]) == 1
        assert "Try float4 vector loads" in state2["memory_markdown"]
    finally:
        server.shutdown()
        server.server_close()

    # Verify CLI report, compare, memory, mcp-config & exports
    assert cli_main(["--repo", str(repo), "tree"]) == 0
    assert cli_main(["--repo", str(repo), "compare", "iter-000", "iter-001"]) == 0
    assert cli_main(["--repo", str(repo), "mcp-config"]) == 0
    out_txt = capsys.readouterr().out
    assert "mcpServers" in out_txt

    md = generate_postmortem_markdown(eng)
    assert "## 3. Per-Shape Champions" in md
    t3_html = render_studio_html(eng, mode="t3")
    assert "Compare A vs B" in t3_html
