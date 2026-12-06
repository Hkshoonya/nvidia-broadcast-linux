# Experimental Nix CPU package qualification

This is an interim x86_64 CPU package and NixOS module. GPU inference, CuPy and
meeting transcription remain outside its closure. The in-app installer cannot
modify the Nix-owned runtime. No real NixOS camera/microphone/virtual-device
acceptance is implied by evaluation or a generated-data build check.

The source refresh pins current Nixpkgs and the official PSF CPython 3.13.18
source, plus exact canonical PyPI inputs for Pillow, certifi, filelock, charset-normalizer,
urllib3 and Setuptools. `security-inputs.json` records source URLs and hashes. Current
application requirement bounds are preserved; the old AV relaxation and obsolete
OpenCV removal are absent. The OpenCV contrib metadata/provider must pass the
actual CPU dependency-closure check. Nixpkgs-native patches and the new Python
microrelease remain subject to an actual hermetic build, not static assertions.
Native build/host/target interpreter aliases explicitly share the selected
CPython source. Before compilation, actual Nix evaluation records all six
interpreter source versions, final URLs and normalized hashes, and requires each
to match the reviewed PSF input. Build, host and target must be the same native
x86_64-linux platform; cross-compilation is unsupported.
The full baseline also exposed virtualenv 21.6.1's declared `filelock<4`
requirement conflicting with the application's required filelock 4.2.1. The
local candidate selects virtualenv 21.15.14 and python-discovery 1.9.10 from
canonical, hash-pinned pure-Python wheels. The Nix test hooks take their tests
from separately pinned source archives for the exact same releases and keep
the existing network exclusions. These build tools stay outside the finished
app's dependencies.

The December refresh selects charset-normalizer 3.5.3, whose upstream source
allows Setuptools 84.1.0. It retains the upstream test and import checks on the
default Python build. Filelock 4.3.3 uses its hash-pinned upstream wheel and
same-release test source. The installed wheel runs through the Nix test hook
with the existing virtualenv dependency cycle excluded at its new test path.
The python-discovery suite uses a test-only ownership fixture for the single-UID
Nix Linux sandbox. Host root is unmapped inside this sandbox. The fixture
normalizes only the sandbox root inode for the upstream cache tests and leaves
the installed wheel and its nested-directory checks intact.
Before compilation, a separate mandatory Nix evaluation checks the actual
wheel and test source identities and their direct dependency versions. It
rejects stale inputs and incompatible dependency selections. The full hosted
check still needs to exercise installation, upstream tests and the finished
application runtime.
The one Nix mimetypes patch is ported to the exact 3.13.18 source, preserving its
upstream Windows security branch while using the declared Nix mailcap database
on Linux. A finished-interpreter check requires that sole database and a real
MIME lookup. Other interpreter patches are retained.

Run `python3 nix/source_files.py` after staging intended source changes. The
manifest covers Git-tracked application/test/documentation inputs and excludes
the flake/Nix expressions themselves. The normal source test and hosted workflow
refuse a stale manifest.

The hosted workflow has two separate stages:

1. With an unmatched lock, a PR or manual `prepare-lock` operation only resolves
   the exact committed Nixpkgs revision and retains its lock and bounded metadata.
   The CPU qualification job is skipped. Review the generated input identity and
   commit that lock before proceeding. A green preparation run is not a package
   build or support/merge qualification.
2. With the reviewed lock committed, qualification refuses lock updates, records
   the official signed-cache dry-run forecast, and applies derivation/download/
   storage/time/log bounds before building the package and its checks. A budget
   failure is preserved as a failure; no requirements or tests are weakened to
   obtain a pass. Only small evidence files are uploaded, never binaries, cache
   contents, release assets or credentials.

Normal qualification retains its 60-minute job, 40-minute build-command bound,
200-derivation, 8 GiB download and 12 GiB unpacked limits. The maintainer-controlled
exact `nix-full-rebuild` PR label selects a separate finite rebuild. That selection
persists across PR updates until the label is removed. Unrelated label edits do
not start or cancel qualification. Once this workflow is on the default branch, a manual `qualify` run
also offers the explicit `full-rebuild` profile; preparation stays standard.

The full profile uses the same standard GitHub-hosted Ubuntu runner, dependencies,
tests and signed official cache. Before bootstrap it requires at least 4 CPUs,
14 GiB RAM and 75 GiB free space. Its finite limits are a 300-minute job,
270-minute build command, 900 derivations, 8 GiB downloads, 24 GiB unpacked data,
30 GiB scratch allowance and 10 GiB free-space floor. The controller also stops
if observed filesystem growth exceeds 60 GiB against the single pre-bootstrap
baseline; that baseline is never reset between commands. Logs remain bounded to
2 MiB per stream. A limit failure stops this job's fresh daemon and remains a
failed qualification. This opt-in does not authorize paid runners or any cache,
binary or release publication.

Bootstrap runs only on disposable GitHub-hosted Linux x86_64 workers. It verifies
the official Nix 2.35.4 installer before execution; that installer verifies its
binary archive before extraction. This replaces 2.35.2, which is affected by
[daemon repair privilege escalation](https://github.com/NixOS/nix/security/advisories/GHSA-jwvx-xq5j-gc56)
and [multi-user installer ownership](https://github.com/NixOS/nix/security/advisories/GHSA-hf6w-2rg9-v84g)
defects. Bootstrap uses HTTPS and fixed checksums; the application build's sandbox
and locked sources are a separate trust boundary. No local Nix installation is
needed to review or run the source/controller failure tests.

The runtime check uses a clean environment with the finished app's interpreter
and app-only dependencies, separate from pytest and build tools. It checks actual
single-owner installed/imported suppliers, CPU inference, AV/RNNoise processing,
isolated MediaPipe imports and model initialization, resources/source identity,
and the actual packaged recording smoke test. Generated media does not substitute
for physical camera or audio acceptance.
Both entrypoints reuse the pinned Python hook's argv0 preamble and GApps setup,
adding only the app directory; the interpreter's merged prefix supplies its
dependencies. Base-interpreter build/help checks retain their declared dependency
paths. The single-owner checks are unchanged.
The small runtime JSON also preserves the complete normalized installed Python
name-to-version-list mapping, including duplicate entries, for supplier review.
The Requests trust proof captures its actual configured context immediately
before socket wrapping, with the transport replaced to prohibit networking;
Requests need not expose that context in its pool-construction metadata.

A clean runtime environment defaults both OpenSSL certificate-file variables to
the exact upstream certifi bundle and an empty capath. The proof compares default
stdlib and Requests adapter trust roots and requires certificate/hostname checks,
then verifies CPython's compromised-intermediate fixture fails with code 28 even
when its root is explicitly trusted. External `NIX_SSL_CERT_FILE`, `SSL_CERT_FILE`,
`SSL_CERT_DIR` or Requests trust overrides are user/host configuration outside
that default-context qualification.

Application and supplier notices must survive packaging/fixups. A Python wrapper's
BSD metadata does not establish the complete licensing of bundled FFmpeg/codecs,
native libraries, models or the interpreter. Complete native/license inventory,
current advisory review and real NixOS/device acceptance remain separate work;
this draft tooling is not a public launch or complete release-security claim.
Supplier notice comparisons include package-level `ThirdPartyNotices.txt` and
the complete MediaPipe notice. Before decompression they enforce 2 MiB per member,
2 MiB per wheel, 4 MiB and 128 notices across all six wheels, plus 20,000 ZIP
members per wheel.
The pinned inputs contain 28 selected members totaling 2,057,408 bytes; each
installed notice must still match its source wheel exactly.
