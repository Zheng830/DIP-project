"""Opt-in HTTPS demo for phones on a trusted LAN. Run python -B mobile_server.py."""
import argparse
import hashlib
import ipaddress
import os
from pathlib import Path
import secrets
import shutil
import socket
import ssl
import subprocess
import tempfile

from flask import Response, request
from werkzeug.serving import make_server

from app import app


def private_address(host):
    if host:
        candidates = [ipaddress.IPv4Address(host)]
    else:
        candidates = [ipaddress.IPv4Address(ip) for ip in
                      set(socket.gethostbyname_ex(socket.gethostname())[2])]
    networks = [ipaddress.ip_network(net) for net in
                ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
    allowed = [ip for ip in candidates if any(ip in net for net in networks)]
    if len(allowed) != 1:
        raise SystemExit("Use --host with this computer's private Wi-Fi IPv4 address.")
    return str(allowed[0])


def demo_certificates(host, folder):
    """Use a short-lived issuer for one IP. The signing password never persists."""
    openssl = shutil.which("openssl") or shutil.which(
        "openssl", path=r"C:\Program Files\Git\mingw64\bin"
    )
    if not openssl:
        raise SystemExit("Install OpenSSL 3 or provide --cert and --key.")

    def run(*args, password=None):
        result = subprocess.run([openssl, *args], input=password, capture_output=True)
        if result.returncode:
            raise SystemExit(result.stderr.decode(errors="replace"))
        return result.stdout

    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    cert, key, public = folder / "server.pem", folder / "server.key", folder / "ALPR-demo.cer"
    if all(p.is_file() for p in (cert, key, public)) and not subprocess.run(
        [openssl, "x509", "-in", cert, "-noout", "-checkend", "3600"],
        capture_output=True
    ).returncode:
        return cert, key, public

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp)
        issuer, signing_key = temp / "issuer.pem", temp / "issuer.key"
        csr = temp / "server.csr"
        password = (secrets.token_hex(32) + "\n").encode()
        ec = ("-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1")
        run("req", "-new", "-x509", *ec, "-sha256", "-days", "31",
            "-subj", f"/CN=ALPR demo {host} {secrets.token_hex(3)}",
            "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign",
            "-keyout", signing_key, "-passout", "stdin", "-out", issuer, password=password)
        run("req", "-new", *ec, "-noenc", "-subj", f"/CN={host}",
            "-addext", f"subjectAltName=IP:{host}",
            "-addext", "basicConstraints=critical,CA:FALSE",
            "-addext", "keyUsage=critical,digitalSignature",
            "-addext", "extendedKeyUsage=serverAuth",
            "-keyout", temp / key.name, "-out", csr)
        run("x509", "-req", "-in", csr, "-CA", issuer, "-CAkey", signing_key,
            "-passin", "stdin", "-set_serial", "0x" + secrets.token_hex(16),
            "-days", "30", "-sha256", "-copy_extensions", "copy",
            "-out", temp / cert.name, password=password)
        run("verify", "-CAfile", issuer, "-verify_ip", host,
            "-purpose", "sslserver", temp / cert.name)
        run("x509", "-in", issuer, "-outform", "DER", "-out", temp / public.name)
        for path in (key, public, cert):
            (temp / path.name).replace(path)
    return cert, key, public


def protect_demo(password):
    @app.before_request
    def check_access():
        auth = request.authorization
        if not (auth and auth.type == "basic" and auth.username == "alpr"
                and secrets.compare_digest((auth.password or "").encode(), password.encode())):
            return Response("Sign in with the credentials shown on the computer.", 401,
                            {"WWW-Authenticate": 'Basic realm="ALPR demo"'})
        if request.method == "POST" and request.origin and request.origin != request.host_url.rstrip("/"):
            return Response("Only same-origin requests are allowed.", 403)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Private Wi-Fi IPv4 address on this computer")
    parser.add_argument("--port", type=int, default=5443)
    parser.add_argument("--cert", type=Path, help="Optional trusted PEM certificate chain")
    parser.add_argument("--key", type=Path, help="PEM private key for --cert")
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("Supply both --cert and --key.")
    host = private_address(args.host)
    cert, key = args.cert, args.key
    if not cert:
        home = Path(os.environ.get("LOCALAPPDATA", Path.home()))
        cert, key, public = demo_certificates(host, home / "ALPR-demo" / host)
        print("For your own test phones only. Transfer this public certificate privately:")
        print(public)
        print("SHA-256", hashlib.sha256(public.read_bytes()).hexdigest())
        print("Never share server.key. Remove the demo trust profile after testing.")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    password = secrets.token_hex(6)
    protect_demo(password)
    with make_server(host, args.port, app, threaded=True, ssl_context=context) as server:
        print(f"Phone URL  https://{host}:{server.server_port}/")
        print(f"Username  alpr    Temporary password  {password}", flush=True)
        print("Press Ctrl+C to stop the demo.")
        server.serve_forever()


if __name__ == "__main__":
    main()
