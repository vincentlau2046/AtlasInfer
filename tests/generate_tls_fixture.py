"""Create a localhost-only CA and server fixture in the test build, never in source."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def generate(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory)

        def openssl(*args):
            subprocess.run(["openssl", *args], cwd=root, check=True)

        (root / "ca.cnf").write_text("""[req]
distinguished_name=dn
prompt=no
x509_extensions=ca
[dn]
CN=Local unit tests
[ca]
basicConstraints=critical,CA:TRUE
keyUsage=critical,keyCertSign,cRLSign
subjectKeyIdentifier=hash
""")
        (root / "server.cnf").write_text("""basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost
""")
        for name in ("ca", "server"):
            openssl("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                    "-out", name + ".key")
        openssl("req", "-x509", "-new", "-key", "ca.key", "-sha256", "-days", "3650",
                "-config", "ca.cnf", "-out", "ca.pem")
        openssl("req", "-new", "-key", "server.key", "-subj", "/CN=localhost",
                "-out", "server.csr")
        openssl("x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
                "-set_serial", "2", "-days", "3650", "-sha256", "-extfile", "server.cnf",
                "-out", "server.pem")
        openssl("verify", "-CAfile", "ca.pem", "-purpose", "sslserver", "server.pem")
        header = root / "local_tls_material.h"
        with header.open("x") as f:
            for symbol, filename in (("kCa", "ca.pem"), ("kServerCertificate", "server.pem"),
                                     ("kServerKey", "server.key")):
                data = (root / filename).read_text()
                f.write(f'inline constexpr const char* {symbol} = R"pem({data})pem";\n')
        header.chmod(0o600)
        os.replace(header, output)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
