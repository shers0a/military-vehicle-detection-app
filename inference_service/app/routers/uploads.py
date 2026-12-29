from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError


# Same limit as Pillow's own. It is checked here too, because SAHI turns Pillow's off for the whole
# process (Image.MAX_IMAGE_PIXELS = None) the first time it runs a detection.
MAX_IMAGE_PIXELS = 178_956_970


def read_rgb_image(upload: UploadFile) -> Image.Image:
    try:
        image = Image.open(upload.file)  # reads only the header, so the size is known before decoding
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise Image.DecompressionBombError
        return image.convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail=f"'{upload.filename}' is not a supported image file.")
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail=f"'{upload.filename}' has too many pixels to process safely.")
    # The header was recognised but the pixels could not be decoded: a truncated or corrupted
    # file. Deliberately broad, because Pillow's decoders raise many types (OSError, SyntaxError,
    # IndexError, ...). Must come last: the errors above need their own answers.
    except Exception:
        raise HTTPException(status_code=400, detail=f"'{upload.filename}' is damaged or incomplete.")
