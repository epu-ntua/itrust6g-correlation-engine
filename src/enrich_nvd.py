#!/usr/bin/env python3

import json
import os
from pathlib import Path

import external_sources

V3_DIR = Path(os.getenv("V3_DIR", "data/v3"))
CACHE = V3_DIR / "nvd_cve_meta.json"
CWE_CACHE = V3_DIR / "cwe_names.json"


def main():
    V3_DIR.mkdir(parents=True, exist_ok=True)
    print("📥 NVD CVE metadata sweep")
    external_sources.fetch_nvd_cve_meta(CACHE, api_key=os.getenv("NVD_API_KEY"))
    if not CWE_CACHE.exists():
        try:
            CWE_CACHE.write_text(json.dumps(external_sources.fetch_cwe_names()),
                                 encoding="utf-8")
        except Exception as e:
            print(f"  ⚠️  CWE names unavailable: {e}")
    print("✅ Done")


if __name__ == "__main__":
    main()
