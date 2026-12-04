"""Tests for stale session/temp folder cleanup (all under tmp_path)."""

import os
import time

from mosaic.maintenance import reap_ephemeral, touch_dirs


def _make(path, age_sec, now):
    path.mkdir(parents=True)
    f = path / "paladin_results-1.csv"
    f.write_text("x")
    for p in (f, path):
        os.utime(p, (now - age_sec, now - age_sec))
    return path


def test_removes_only_stale_session_and_temp_slide_dirs(tmp_path):
    now = time.time()
    old_session = _make(tmp_path / "mosaic_user_data" / "sess_old", 48 * 3600, now)
    new_session = _make(tmp_path / "mosaic_user_data" / "sess_new", 60, now)
    old_tmp_slide = _make(tmp_path / "mosaic_slide_abc", 48 * 3600, now)
    unrelated = _make(tmp_path / "something_else", 48 * 3600, now)

    deleted = reap_ephemeral(tmp_path, ttl_sec=12 * 3600, now=now)

    assert deleted == 2
    assert not old_session.exists() and not old_tmp_slide.exists()
    assert new_session.exists() and unrelated.exists()


def test_never_touches_user_storage_even_if_old(tmp_path):
    now = time.time()
    user = tmp_path / "mosaic_user_data" / "alice"
    (user / "slides").mkdir(parents=True)
    (user / "storage_info.json").write_text("{}")
    for p in (user, user / "slides", user / "storage_info.json"):
        os.utime(p, (now - 30 * 24 * 3600, now - 30 * 24 * 3600))

    assert reap_ephemeral(tmp_path, ttl_sec=1, now=now) == 0
    assert (user / "storage_info.json").exists()


def test_recent_file_keeps_old_dir(tmp_path):
    now = time.time()
    sess = _make(tmp_path / "mosaic_user_data" / "sess", 48 * 3600, now)
    fresh = sess / "new.csv"
    fresh.write_text("y")  # just written -> session still active
    assert reap_ephemeral(tmp_path, ttl_sec=12 * 3600, now=now) == 0
    assert sess.exists()


def test_touched_dirs_survive(tmp_path):
    """An analysis in progress touches its folders so they are not reaped."""
    now = time.time()
    sess = _make(tmp_path / "mosaic_user_data" / "sess", 48 * 3600, now)
    link_dir = tmp_path / "mosaic_slide_x"
    link_dir.mkdir()
    (link_dir / "slide.svs").symlink_to(tmp_path / "elsewhere.svs")
    os.utime(link_dir, (now - 48 * 3600, now - 48 * 3600))
    os.utime(link_dir / "slide.svs", (now - 48 * 3600,) * 2, follow_symlinks=False)

    touch_dirs([sess, link_dir, tmp_path / "missing"])  # missing is ignored

    assert reap_ephemeral(tmp_path, ttl_sec=12 * 3600, now=time.time()) == 0
    assert sess.exists() and link_dir.exists()
