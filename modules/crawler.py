import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd

# tweet-harvest menyimpan CSV ke folder tweets-data/ di project root
HARVEST_OUTPUT_DIR = "tweets-data"


def _build_extended_path() -> str:
    """Gabungkan PATH sistem dengan lokasi Node.js/nvm yang umum."""
    paths: list[str] = []

    nvm_base = Path.home() / ".nvm" / "versions" / "node"
    if nvm_base.exists():
        for version_dir in sorted(nvm_base.iterdir(), reverse=True):
            bin_dir = version_dir / "bin"
            if bin_dir.is_dir():
                paths.append(str(bin_dir))

    for extra in (
        "/usr/local/bin",
        "/usr/bin",
        "/snap/bin",
        str(Path.home() / ".local" / "bin"),
    ):
        paths.append(extra)

    paths.append(os.environ.get("PATH", ""))
    return ":".join(p for p in paths if p)


def _resolve_node_binaries() -> tuple[str, str]:
    """
    Temukan path absolut node dan npx.
    Streamlit sering dijalankan tanpa PATH nvm, jadi perlu pencarian eksplisit.
    """
    nvm_base = Path.home() / ".nvm" / "versions" / "node"
    if nvm_base.exists():
        for version_dir in sorted(nvm_base.iterdir(), reverse=True):
            node_p = version_dir / "bin" / "node"
            npx_p = version_dir / "bin" / "npx"
            if node_p.is_file() and npx_p.is_file():
                return str(node_p), str(npx_p)

    extended_path = _build_extended_path()
    node = shutil.which("node", path=extended_path)
    npx = shutil.which("npx", path=extended_path)

    if node and npx:
        return node, npx

    if node and not npx:
        raise RuntimeError(
            "Node.js ditemukan tetapi npx tidak ada. "
            "Instal Node.js lengkap (termasuk npm/npx) via https://nodejs.org "
            "atau jalankan: nvm install --lts"
        )

    raise RuntimeError(
        "Node.js tidak ditemukan. Jalankan setup.sh atau instal Node.js:\n"
        "  curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -\n"
        "  sudo apt-get install -y nodejs"
    )


def normalize_output_name(filename: str) -> str:
    """Normalisasi nama file output tanpa ekstensi .csv."""
    name = filename.strip()
    if name.lower().endswith(".csv"):
        return name[:-4]
    return name


def read_harvest_csv(file_path: Path) -> Optional[pd.DataFrame]:
    """Baca CSV hasil tweet-harvest (delimiter ; atau ,)."""
    if not file_path.exists() or file_path.stat().st_size == 0:
        return None

    from modules.preprocessor import normalize_dataframe_columns

    best_df: Optional[pd.DataFrame] = None
    best_col_count = 0

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(file_path, delimiter=sep, encoding=encoding)
                if len(df.columns) == 0:
                    continue
                df = normalize_dataframe_columns(df)
                if len(df.columns) > best_col_count:
                    best_col_count = len(df.columns)
                    best_df = df
            except Exception:
                continue

    if best_df is not None and not best_df.empty:
        return best_df
    return None


def parse_harvest_output(stdout: str, stderr: str) -> dict:
    """Ekstrak info dari log tweet-harvest."""
    combined = f"{stdout}\n{stderr}"
    saved_paths = re.findall(
        r"(?:saved to|Your tweets saved to):\s*(.+?\.csv)",
        combined,
        flags=re.IGNORECASE,
    )
    no_more = "no more tweets found" in combined.lower()
    return {"saved_paths": saved_paths, "no_more_tweets": no_more}


class TwitterCrawler:
    """Kelas untuk melakukan crawling tweet via tweet-harvest (npx)."""

    def __init__(self, auth_token: str, output_dir: str = HARVEST_OUTPUT_DIR):
        self.auth_token = auth_token
        self.project_root = Path(__file__).parent.parent
        self.output_dir = self.project_root / output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.node_bin, self.npx_bin = _resolve_node_binaries()
        self.subprocess_env = os.environ.copy()
        self.subprocess_env["PATH"] = _build_extended_path()
        self._validate_node()

    def _validate_node(self) -> None:
        """Validasi apakah Node.js dan npx dapat dijalankan."""
        try:
            subprocess.run(
                [self.node_bin, "--version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
                env=self.subprocess_env,
            )
            subprocess.run(
                [self.npx_bin, "--version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
                env=self.subprocess_env,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(
                "Node.js/npx tidak dapat dijalankan. "
                "Pastikan Node.js terinstal dengan benar (npm/npx included)."
            ) from exc

    def _output_candidates(self, filename: str) -> list[Path]:
        """Daftar lokasi kemungkinan file CSV hasil crawling."""
        base = normalize_output_name(filename)
        names = [f"{base}.csv", base]
        dirs = [
            self.output_dir,
            self.project_root / HARVEST_OUTPUT_DIR,
            self.project_root / "data" / "tweets-data",
            self.project_root,
        ]
        seen: set[Path] = set()
        candidates: list[Path] = []
        for d in dirs:
            for name in names:
                p = (d / name).resolve()
                if p not in seen:
                    seen.add(p)
                    candidates.append(p)
        return candidates

    def find_output_file(self, filename: str) -> Optional[Path]:
        """Cari file CSV hasil crawling di semua lokasi yang mungkin."""
        for path in self._output_candidates(filename):
            if path.exists() and path.stat().st_size > 0:
                return path
        return None

    def check_output_file(self, filename: str) -> Optional[pd.DataFrame]:
        """Baca CSV hasil crawling."""
        file_path = self.find_output_file(filename)
        if file_path is None:
            return None
        return read_harvest_csv(file_path)

    def _build_error_message(self, stdout: str, stderr: str, tweets_count: int) -> str:
        """Susun pesan error yang informatif dari log tweet-harvest."""
        combined = f"{stdout}\n{stderr}".strip()
        lower = combined.lower()

        if "401" in combined or "unauthorized" in lower or "not authorized" in lower:
            return "Auth token tidak valid atau expired. Login ulang ke twitter.com dan salin auth_token baru."

        if tweets_count == 0:
            if "no more tweets found" in lower:
                return (
                    "Tidak ada tweet ditemukan untuk keyword ini. Coba:\n"
                    "• Perlebar rentang tanggal (since/until)\n"
                    "• Kurangi filter min_replies/min_faves/min_retweets\n"
                    "• Gunakan keyword lebih umum\n"
                    "• Pastikan auth token masih aktif"
                )
            if not combined:
                return "Tidak ada tweet ditemukan. Periksa keyword dan auth token."

        # Bersihkan npm warnings dari pesan error
        lines = [
            ln for ln in combined.splitlines()
            if ln.strip()
            and not ln.strip().lower().startswith("npm warn")
            and "deprecated" not in ln.lower()
        ]
        if lines:
            # Ambil baris error tweet-harvest terakhir yang relevan
            harvest_lines = [ln for ln in lines if "[v" in ln or "tweet" in ln.lower()]
            if harvest_lines:
                return harvest_lines[-1]
            return lines[-1]

        return "Tidak ada tweet ditemukan. Coba ubah keyword atau perpanjang rentang tanggal."

    def _run_harvest(
        self,
        filename: str,
        extra_args: list[str],
        limit: int,
    ) -> dict:
        """Jalankan perintah tweet-harvest dan kembalikan hasil."""
        output_name = normalize_output_name(filename)
        # tweet-harvest menyimpan ke tweets-data/{nama}.csv
        cmd = [
            self.npx_bin,
            "--yes",
            "tweet-harvest@latest",
            "-o",
            f"{output_name}.csv",
            "-l",
            str(limit),
            "--token",
            self.auth_token,
            *extra_args,
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
                cwd=str(self.project_root),
                env=self.subprocess_env,
            )
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "file_path": "",
                "error": "Crawling timeout. Coba kurangi jumlah limit tweet.",
                "tweets_count": 0,
                "stdout": "",
                "stderr": "",
                "warnings": [],
            }

        harvest_info = parse_harvest_output(result.stdout, result.stderr)

        # Cek path dari log tweet-harvest jika ada
        file_path: Optional[Path] = None
        for logged in harvest_info["saved_paths"]:
            logged_path = Path(logged.strip())
            if not logged_path.is_absolute():
                logged_path = self.project_root / logged_path
            if logged_path.exists():
                file_path = logged_path
                break

        if file_path is None:
            file_path = self.find_output_file(output_name)

        df = read_harvest_csv(file_path) if file_path else None
        tweets_count = len(df) if df is not None else 0

        warnings: list[str] = []
        if harvest_info["no_more_tweets"] and tweets_count > 0:
            warnings.append(
                f"Tweet-harvest berhenti setelah {tweets_count} tweet "
                "(tidak ada tweet lagi untuk keyword ini)."
            )

        # Sukses jika ada data — "No more tweets found" bukan error fatal
        if tweets_count > 0 and file_path is not None:
            return {
                "success": True,
                "file_path": str(file_path),
                "error": "",
                "tweets_count": tweets_count,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "warnings": warnings,
            }

        error_msg = self._build_error_message(result.stdout, result.stderr, tweets_count)
        return {
            "success": False,
            "file_path": str(file_path) if file_path else "",
            "error": error_msg,
            "tweets_count": tweets_count,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "warnings": warnings,
        }

    def crawl_by_keyword(self, keyword: str, limit: int, filename: str) -> dict:
        """Crawl tweet berdasarkan keyword pencarian."""
        return self._run_harvest(
            filename=filename,
            extra_args=["-s", keyword],
            limit=limit,
        )

    def crawl_by_thread(self, thread_url: str, limit: int, filename: str) -> dict:
        """Crawl tweet dari URL thread Twitter/X."""
        return self._run_harvest(
            filename=filename,
            extra_args=["--thread", thread_url],
            limit=limit,
        )
