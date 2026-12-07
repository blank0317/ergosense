import sys, qrcode
if len(sys.argv) != 2:
    raise SystemExit("Usage: python generate_qr.py https://your-deployed-app-url")
url=sys.argv[1].strip()
if not url.startswith(("https://","http://")):
    raise SystemExit("Provide the complete public URL.")
qrcode.make(url).save("ErgoSense_QR.png")
print("Saved ErgoSense_QR.png")
