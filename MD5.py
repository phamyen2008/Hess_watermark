
import hashlib
from hmac import digest

text = "Pham Thi Yen, LQDTU, 2025"
digest = hashlib.sha256(text.encode('utf8')).hexdigest()
print("MD5 digest:",digest)