r"""BioSample → BioProject(s), from ENA, for a cohort of BioSample accessions.

The map `PROJECT_STATE.md` §3.9 records as missing. Attributing a genome to a published study by **PubMed
ID** is a lower bound and always will be: our ``cohort.csv`` ``study`` column is blank for 638 of the 9,017
PsA genomes, four of ARDaP's twelve cited studies match no BioSample by PMID at all, and the thirteenth — the
CDC & FDA AR Isolate Bank, ``PRJNA317143`` — has no paper, so no PMID and no author name can reach it. The
BioProject is the key the papers' own Data-availability sections use, and it is the one that closes those
gaps: ``SAMN04901644`` comes back ``PRJEB45977;PRJNA317143``, which no PMID match would have found.

**Asked from our side, not the study's.** Querying ENA for a BioProject's samples misses whatever sits under a
child project — ``PRJNA317143`` is an umbrella and returns 51 runs, far fewer than the bank holds. Asking each
of *our* BioSamples which studies it belongs to has no such hole: a sample's answer lists every study it is
in, so an umbrella's children are named individually and the membership test is exact for the cohort we have.

ENA's portal ``search`` endpoint takes a batch of accessions by POST (``includeAccessions``, with
``includeAccessionType=sample``) and returns ``study_accession`` as a ``;``-joined list. A sample ENA does not
hold comes back with no row, which is recorded as an empty value rather than dropped, so "not in ENA" and "in
ENA, in no study" stay distinguishable. Nothing about the user or the project is sent: the request body is
accession identifiers and field names.

Organism-agnostic — it takes a list of accessions and knows nothing else. It lives here because the PsA/ARDaP
comparison is its first consumer.

Example::

    uv run --no-sync python -m bacpredict.apps.pa.ena_biosample_studies \
      --samples $AMR/processed/paeruginosa_cabbage_v2/cohort.csv \
      --out $AMR/raw/paeruginosa/biosample_studies.tsv
"""

from __future__ import annotations

import argparse
import logging
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ENA_SEARCH = "https://www.ebi.ac.uk/ena/portal/api/search"
# a generic client name: ENA asks automated clients to identify themselves, and nothing about the user or the
# project belongs in a request to an outside service
USER_AGENT = "bacpredict-research-client"
OUT_COLUMNS = ("Sample", "study_accessions", "n_studies", "in_ena")


def ssl_context() -> ssl.SSLContext:
    """A verifying TLS context that works on a cluster login node as well as a laptop.

    CSD3's uv-managed CPython has no CA bundle of its own, so the stock context fails every HTTPS request with
    ``CERTIFICATE_VERIFY_FAILED`` — measured 2026-11-29, which is why the repo's other ENA fetches shell out to
    ``curl`` (it uses the system store). ``certifi`` ships with this environment and carries the bundle, so it
    is preferred; the system store at ``/etc/pki/tls/certs/ca-bundle.crt`` is the fallback. Verification is
    never turned off: an unverified fetch of a public record is still an unverified fetch.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        system = Path("/etc/pki/tls/certs/ca-bundle.crt")
        return ssl.create_default_context(cafile=str(system)) if system.exists() else ssl.create_default_context()


def read_samples(path: Path, column: str = "Sample") -> list[str]:
    """Accessions from a one-per-line list or from ``column`` of a CSV/TSV, de-duplicated, order kept."""
    text = path.read_text()
    first = text.split("\n", 1)[0]
    if "," in first or "\t" in first:
        sep = "\t" if "\t" in first and "," not in first else ","
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        if column not in df.columns:
            raise ValueError(f"{path}: no {column!r} column; has {list(df.columns)[:15]}")
        values = df[column].tolist()
    else:
        values = text.split()
    return list(dict.fromkeys(v.strip() for v in values if v.strip()))


def fetch_batch(accessions: Sequence[str], *, timeout: int = 180, attempts: int = 4) -> dict[str, str]:
    """One POST → ``{sample_accession: ';'-joined study accessions}`` for the samples ENA holds."""
    body = urllib.parse.urlencode({
        "result": "sample",
        "fields": "sample_accession,study_accession",
        "format": "tsv",
        "limit": "0",
        "includeAccessionType": "sample",
        "includeAccessions": ",".join(accessions),
    }).encode()
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(
                ENA_SEARCH, data=body,
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response:
                text = response.read().decode()
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError):
                raise RuntimeError(
                    f"ENA's certificate could not be verified: {exc}. This is a local trust-store problem, not "
                    "a network one — install certifi in this environment or set SSL_CERT_FILE to the system CA "
                    "bundle. It is never fixed by turning verification off.") from exc
            if attempt == attempts:
                raise RuntimeError(f"ENA refused {len(accessions)} accessions after {attempts} attempts: {exc}") from exc
            wait = 2 ** attempt
            logger.warning("ENA attempt %d/%d failed (%s): retrying in %ds", attempt, attempts, exc, wait)
            time.sleep(wait)
    else:  # pragma: no cover - the loop either breaks or raises
        raise RuntimeError(str(last))

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {}
    header = lines[0].split("\t")
    if "sample_accession" not in header:
        raise RuntimeError(f"ENA returned no sample_accession column: {lines[0]!r}")
    i_sample, i_study = header.index("sample_accession"), header.index("study_accession")
    out: dict[str, str] = {}
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) <= max(i_sample, i_study):
            continue
        out[parts[i_sample].strip()] = parts[i_study].strip()
    return out


def fetch_studies(accessions: Iterable[str], *, batch: int = 500, pause: float = 0.2) -> pd.DataFrame:
    """Every accession's studies → a frame of :data:`OUT_COLUMNS`, one row per accession, order kept.

    An accession ENA does not hold keeps its row with ``in_ena`` ``False`` and no studies, so a later read can
    tell "ENA has never heard of this" from "ENA has it and it is in no study".
    """
    accessions = list(dict.fromkeys(accessions))
    found: dict[str, str] = {}
    for start in range(0, len(accessions), batch):
        chunk = accessions[start : start + batch]
        found.update(fetch_batch(chunk))
        logger.info("ENA: %d/%d accessions asked, %d answered so far",
                    min(start + batch, len(accessions)), len(accessions), len(found))
        if pause:
            time.sleep(pause)
    rows = [{"Sample": a, "study_accessions": found.get(a, ""),
             "n_studies": len([s for s in found.get(a, "").split(";") if s.strip()]),
             "in_ena": a in found} for a in accessions]
    return pd.DataFrame(rows, columns=list(OUT_COLUMNS))


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: fetch the map and write it (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True,
                    help="one accession per line, or a CSV/TSV with a Sample column")
    ap.add_argument("--column", default="Sample", help="the accession column, for a CSV/TSV input")
    ap.add_argument("--out", type=Path, required=True, help="output TSV")
    ap.add_argument("--batch", type=int, default=500, help="accessions per POST")
    ap.add_argument("--pause", type=float, default=0.2, help="seconds between POSTs")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"{args.out} exists: pass --overwrite to replace it")
    accessions = read_samples(args.samples, args.column)
    logger.info("asking ENA about %d accessions in batches of %d", len(accessions), args.batch)
    df = fetch_studies(accessions, batch=args.batch, pause=args.pause)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    tmp.write_text("# fetched_utc=" + datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n"
                   + df.to_csv(sep="\t", index=False, lineterminator="\n"))
    tmp.replace(args.out)
    missing = int((~df["in_ena"]).sum())
    nostudy = int((df["in_ena"] & (df["n_studies"] == 0)).sum())
    print(f"wrote {args.out}: {len(df)} accessions, {len(df) - missing} in ENA, {missing} not in ENA, "
          f"{nostudy} in ENA but in no study")
    multi = df[df["n_studies"] > 1]
    print(f"{len(multi)} accessions are in more than one study (max {int(df['n_studies'].max())})")
    top = (df["study_accessions"].str.split(";").explode().str.strip().replace("", pd.NA).dropna()
           .value_counts().head(15))
    print("most common studies:\n" + top.to_string())
    sys.exit(0)


if __name__ == "__main__":
    main()
