"""GDC downloads are capped even when the fetch that started one is cancelled."""

import threading
import time

from mosaic import tcga


def test_downloads_beyond_the_cap_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(tcga, "_download_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(tcga, "get_cached_slide_path", lambda *a, **k: None)
    monkeypatch.setattr(tcga, "_get_gdc_token", lambda: None)
    active, peak, lock = [0], [0], threading.Lock()

    def download(file_uuid, cache_dir, token, progress_callback):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)
        with lock:
            active[0] -= 1
        return tmp_path / f"{file_uuid}.svs"

    monkeypatch.setattr(tcga, "_download_slide", download)
    threads = [
        threading.Thread(target=tcga.fetch_slide_by_uuid, args=(f"uuid-{i}", tmp_path))
        for i in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1
