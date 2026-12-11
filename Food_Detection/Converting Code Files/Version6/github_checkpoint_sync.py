"""Centralized GitHub Releases checkpoint sync & auto-resume for Colab V6/V7 notebooks.

Replaces Google Drive mounting so any Colab account can resume checkpoints from
and back up checkpoints to GitHub Releases (supports up to 2 GB per asset).
"""

from __future__ import annotations

import os
import shutil
import time
import requests

DEFAULT_REPO = "Dharmenthiran-spi/SouthIndian_Food_Nutrition"
DEFAULT_TAG = "v6-checkpoints"


def atomic_copy(src: str, dst: str) -> None:
    if not src or not os.path.exists(src):
        return
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def get_github_token() -> str:
    """Resolve GITHUB_TOKEN from env or Google Colab Secrets (userdata)."""
    tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from google.colab import userdata  # type: ignore
        tok = (userdata.get("GITHUB_TOKEN") or "").strip()
        if tok:
            os.environ["GITHUB_TOKEN"] = tok
            return tok
    except Exception:
        pass
    return ""


def _gh_headers(token: str = "") -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def ensure_github_release(repo: str = DEFAULT_REPO, tag: str = DEFAULT_TAG, token: str = "") -> dict | None:
    """Fetch existing release for `tag` or create it if `token` is provided."""
    api_base = f"https://api.github.com/repos/{repo}/releases"
    r = requests.get(f"{api_base}/tags/{tag}", headers=_gh_headers(token), timeout=30)
    if r.status_code == 200:
        return r.json()
    if r.status_code == 404 and token:
        cr = requests.post(
            api_base,
            headers=_gh_headers(token),
            json={
                "tag_name": tag,
                "name": f"Training Checkpoints ({tag})",
                "body": "Centralized training checkpoints for cross-account Colab resume.",
                "draft": False,
                "prerelease": True,
            },
            timeout=30,
        )
        if cr.status_code in (200, 201):
            return cr.json()
        print(f"⚠️ [GitHub Sync] Failed to create release {tag}: HTTP {cr.status_code} {cr.text[:200]}")
    elif r.status_code not in (200, 404):
        print(f"⚠️ [GitHub Sync] Release lookup {tag} returned HTTP {r.status_code}: {r.text[:200]}")
    return None


def verify_github_write_access(repo: str = DEFAULT_REPO, tag: str = DEFAULT_TAG, token: str = "") -> bool:
    """Verify token validity and release access before training starts."""
    tok = token or get_github_token()
    if not tok:
        print("⚠️ [GitHub Sync] No GITHUB_TOKEN found — checkpoints will NOT be backed up to GitHub!")
        return False
    r = requests.get(f"https://api.github.com/repos/{repo}", headers=_gh_headers(tok), timeout=20)
    if r.status_code != 200:
        print(f"❌ [GitHub Sync] Token check failed for {repo}: HTTP {r.status_code} {r.text[:200]}")
        return False
    perms = r.json().get("permissions") or {}
    if perms and not perms.get("push", False):
        print(f"❌ [GitHub Sync] Token lacks push/write permission on {repo} (permissions={perms}).")
        return False
    rel = ensure_github_release(repo=repo, tag=tag, token=tok)
    if not rel:
        print(f"❌ [GitHub Sync] Could not access or create release '{tag}'.")
        return False
    print(f"✅ [GitHub Sync] Verified write access to {repo} release '{tag}'.")
    return True


def upload_to_github_release(
    local_path: str,
    asset_name: str,
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    token: str = "",
) -> bool:
    """Upload/replace a single asset in GitHub Releases with retry and error logging."""
    if not token:
        return False
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        return False

    for attempt in range(2):
        rel = ensure_github_release(repo=repo, tag=tag, token=token)
        if not rel:
            return False

        for asset in rel.get("assets", []):
            if asset.get("name") == asset_name:
                dr = requests.delete(
                    f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}",
                    headers=_gh_headers(token),
                    timeout=30,
                )
                if dr.status_code not in (200, 204, 404):
                    print(f"⚠️ [GitHub Sync] Delete old {asset_name} failed: HTTP {dr.status_code} {dr.text[:150]}")

        upload_url = rel["upload_url"].split("{")[0]
        try:
            with open(local_path, "rb") as fh:
                up = requests.post(
                    upload_url,
                    params={"name": asset_name},
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/octet-stream",
                    },
                    data=fh,
                    timeout=300,
                )
            if up.status_code in (200, 201):
                return True
            print(f"❌ [GitHub Sync] Upload {asset_name} failed (attempt {attempt+1}): HTTP {up.status_code} {up.text[:200]}")
        except Exception as exc:
            print(f"⚠️ [GitHub Sync] Upload {asset_name} error (attempt {attempt+1}): {exc}")
        time.sleep(2)
    return False


def sync_files_to_github(
    file_map: dict[str, str],
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    token: str = "",
) -> list[str]:
    """Upload `{asset_name: local_path}` to GitHub Releases. Returns uploaded asset names."""
    tok = token or get_github_token()
    if not tok:
        print("⚠️ [GitHub Sync] Skipped upload — GITHUB_TOKEN is not set!")
        return []
    uploaded = []
    for asset_name, local_path in file_map.items():
        if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
            if upload_to_github_release(local_path, asset_name, repo=repo, tag=tag, token=tok):
                uploaded.append(asset_name)
    return uploaded


def download_from_github_release(
    asset_name: str,
    dst_path: str,
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    token: str = "",
) -> bool:
    """Download an asset from GitHub Releases atomically to `dst_path`."""
    tok = token or get_github_token()
    url = f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"
    headers = {"Accept": "application/octet-stream"}
    if tok:
        rel = ensure_github_release(repo=repo, tag=tag, token=tok)
        if rel:
            for asset in rel.get("assets", []):
                if asset.get("name") == asset_name:
                    url = asset["url"]
                    headers["Authorization"] = f"Bearer {tok}"
                    break
    try:
        r = requests.get(url, headers=headers, stream=True, timeout=180, allow_redirects=True)
        if r.status_code != 200:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        tmp = dst_path + ".tmp"
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        if os.path.getsize(tmp) > 0:
            os.replace(tmp, dst_path)
            return True
        if os.path.exists(tmp):
            os.remove(tmp)
    except Exception as exc:
        print(f"⚠️ [GitHub Sync] Download {asset_name} failed: {exc}")
    return False
