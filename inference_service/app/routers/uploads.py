from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError


def read_rgb_image(upload: UploadFile) -> Image.Image:
    try:
        return Image.open(upload.file).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail=f"'{upload.filename}' is not a supported image file.")
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail=f"'{upload.filename}' has too many pixels to process safely.")
    # The header was recognised but the pixels could not be decoded: a truncated or corrupted
    # file. Deliberately broad, because Pillow's decoders raise many types (OSError, SyntaxError,
    # IndexError, ...). Must come last: the errors above need their own answers.
    except Exception:
        raise HTTPException(status_code=400, detail=f"'{upload.filename}' is damaged or incomplete.")
