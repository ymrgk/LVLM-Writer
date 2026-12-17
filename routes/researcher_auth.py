"""LVLM-Writer - Researcher Authentication

Creates a local researcher account with a hashed password.
Stores settings outside the project and its Database folder.

Run once: python routes/researcher_auth.py --setup
"""

from pathlib import Path
from getpass import getpass
import argparse
import json
import os
import secrets

from werkzeug.security import generate_password_hash


# giris ayarlarini proje klasoru yerine kullanicinin ev klasorune kaydeder
CONFIG_FOLDER = Path.home() / ".config" / "lvlm-writer"
CONFIG_FILE = CONFIG_FOLDER / "researcher_auth.json"
RESEARCHER_USERNAME = "researcher"


# kaydedilen hash ve gizli anahtar bilgilerini yerel dosyadan okur
def load_researcher_config():
    # ilk kurulum yapilmadiysa henuz researcher hesabi bulunmaz
    if not CONFIG_FILE.is_file():
        return None

    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        config = json.load(file)

    # eksik veya bozuk ayarlarla giris sistemini baslatmiyoruz
    required = ("username", "password_hash", "secret_key")
    if not all(isinstance(config.get(name), str) and config[name] for name in required):
        raise ValueError("Invalid researcher configuration file")
    return config


# sifreyi iki kez isteyip sadece hash degerini kaydeder
def setup_researcher():
    # hesap daha once kurulduysa var olan sifreyi degistirmiyoruz
    if CONFIG_FILE.exists():
        print("ERROR: Researcher account is already configured")
        return False

    print("RESEARCHER ACCOUNT SETUP")
    print("Username:", RESEARCHER_USERNAME)

    # getpass sayesinde terminale yazilan sifre ekranda gorunmez
    password = getpass("New password (at least 12 characters): ")
    confirm = getpass("Confirm password: ")

    if len(password) < 12:
        print("ERROR: Password must contain at least 12 characters")
        return False
    if password != confirm:
        print("ERROR: Passwords do not match")
        return False

    # orijinal sifre yerine tek yonlu hash ve rastgele session anahtari tutar
    config = {
        "username": RESEARCHER_USERNAME,
        "password_hash": generate_password_hash(password),
        "secret_key": secrets.token_urlsafe(48),
    }

    # ayar klasorunu sadece mevcut kullanicinin okuyabilecegi sekilde olusturur
    CONFIG_FOLDER.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(CONFIG_FOLDER, 0o700)

    # x modu var olan dosyanin yanlislikla uzerine yazilmasini engeller
    descriptor = os.open(CONFIG_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    os.chmod(CONFIG_FILE, 0o600)

    print("Researcher account created successfully")
    print("Credentials saved outside the project folder")
    print("Restart Flask to enable researcher login")
    return True


# terminalden ilk hesap kurulumunu baslatir
def main():
    parser = argparse.ArgumentParser(description="LVLM-Writer Researcher Authentication")
    parser.add_argument("--setup", action="store_true", help="Create researcher account")
    args = parser.parse_args()

    if args.setup:
        setup_researcher()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
