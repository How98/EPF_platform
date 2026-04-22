from pathlib import Path
import lzma
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
MASTER_DIRECTORY = Path(__file__).parent.parent

DB_PATH = MASTER_DIRECTORY / "data/database/ENTSOE.db"
COMPRESSED_PATH = MASTER_DIRECTORY / "data/database/ENTSOE.db.xz"


def function_to_compress(input_path: Path = DB_PATH, output_path: Path = COMPRESSED_PATH) -> None:
    """Create an .xz compressed copy of the database file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("rb") as src, lzma.open(output_path, "wb", preset=9) as dst:
        dst.write(src.read())
    print(f"Compressed: {input_path} -> {output_path}")


def function_to_decompress(input_path: Path = COMPRESSED_PATH, output_path: Path = DB_PATH) -> None:
    """Restore the .db file from an .xz compressed copy."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(input_path, "rb") as src, output_path.open("wb") as dst:
        dst.write(src.read())
    print(f"Decompressed: {input_path} -> {output_path}")


if __name__ == "__main__":
    choice = input("Type 'c' to compress or 'd' to decompress: ").strip().lower()
    if choice == "c":
        function_to_compress()
    elif choice == "d":
        function_to_decompress()
    else:
        print("Invalid option. Use 'c' or 'd'.")
