"""Photo checks shared by the contract-3 validator (pattern reused from the pilot kit's validator).

A photo passes only if it is a JPEG that fully decodes and carries no GPS coordinates, in either EXIF
or XMP metadata."""
import io

GPS_IFD, GPS_LAT, GPS_LON = 0x8825, 2, 4
XMP_GPS_MARKERS = (b"GPSLatitude", b"GPSLongitude")


def check_image_bytes(b):
    """Return (errors, warnings) for one photo file's bytes. Needs Pillow."""
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    errs, warns = [], []
    if not b.startswith(b"\xff\xd8\xff"):
        kind = ("HEIC/HEIF/AVIF" if b[4:8] == b"ftyp" else "PNG" if b.startswith(b"\x89PNG") else "unknown")
        return [f"not a JPEG file (looks {kind})"], warns
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
    except Exception as ex:                         # any decoder failure means the copy is unusable
        return [f"JPEG does not fully decode (truncated or corrupt copy?): {ex}"], warns
    try:
        gps = im.getexif().get_ifd(GPS_IFD)
        if GPS_LAT in gps or GPS_LON in gps:
            errs.append("GPS coordinates in EXIF")
        elif gps:
            warns.append("empty GPS block in EXIF (no coordinates)")
        xmp = im.info.get("xmp") or b""
        if isinstance(xmp, str):
            xmp = xmp.encode("utf-8", "replace")
        if any(m in xmp for m in XMP_GPS_MARKERS):
            errs.append("GPS coordinates in XMP metadata")
    except Exception as ex:
        errs.append(f"EXIF/XMP metadata could not be read, so location cannot be ruled out: {ex}")
    finally:
        im.close()
    return errs, warns
