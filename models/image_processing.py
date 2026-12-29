"""Read-only inference image preparation, with an optional margin crop."""
from PIL import Image, ImageOps, ImageChops, ImageStat

MAX_IMAGE_WIDTH = 896
ORIGINAL_INPUT = "two_images"
CROPPED_INPUT = "two_images_cropped_v1"
INPUT_FORMATS = {
    ORIGINAL_INPUT: "Two handwriting images (full page)",
    CROPPED_INPUT: "Two handwriting images (crop white margins)",
}


def read_rgb(path):
    with Image.open(path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        clean = Image.new("RGB", rgba.size, "white")
        clean.paste(rgba, mask=rgba.getchannel("A"))
    return clean


def color_ranges(image):
    return [high - low for low, high in image.getextrema()]


def is_uniform_image(image):
    # Only flag essentially uniform RGB images. Low contrast is NOT enough
    # to conclude that handwriting is absent.
    return max(color_ranges(image)) <= 4


def crop_white_margins(image):
    """Keep all visibly darker content plus padding; otherwise keep full page."""
    width, height = image.size
    band = max(1, min(12, width // 8, height // 8))
    # Determine the paper color from the four borders. A dark or inconsistent
    # border makes automatic cropping unreliable, so keep the full image.
    borders = [
        image.crop((0, 0, width, band)),
        image.crop((0, height - band, width, height)),
        image.crop((0, 0, band, height)),
        image.crop((width - band, 0, width, height)),
    ]
    medians = [ImageStat.Stat(border).median for border in borders]
    background = tuple(round(sum(m[c] for m in medians) / 4) for c in range(3))
    if min(background) < 160 or any(
        max(m[c] for m in medians) - min(m[c] for m in medians) > 25
        for c in range(3)
    ):
        return image

    # Compare each color channel to the paper, so blue ink is retained.
    difference = ImageChops.subtract(Image.new("RGB", image.size, background), image)
    red, green, blue = difference.split()
    mask = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    # Gentle threshold; very faint or tiny content keeps the original page.
    bbox = mask.point(lambda value: 255 if value >= 10 else 0).getbbox()
    if not bbox:
        return image
    left, top, right, bottom = bbox
    if right - left < 16 or bottom - top < 8:
        return image
    pad = max(20, round(0.06 * max(right - left, bottom - top)))
    box = (
        max(0, left - pad), max(0, top - pad),
        min(width, right + pad), min(height, bottom + pad),
    )
    return image.crop(box)


def prepare_image(path, input_format=ORIGINAL_INPUT):
    if input_format not in INPUT_FORMATS:
        raise ValueError("Unsupported input format")
    clean = read_rgb(path)
    original = clean.size
    if input_format == CROPPED_INPUT:
        if is_uniform_image(clean):
            raise ValueError("Input quality: near-uniform image; no usable contrast")
        clean = crop_white_margins(clean)
    cropped = clean.size
    if clean.width > MAX_IMAGE_WIDTH:
        height = max(1, round(clean.height * MAX_IMAGE_WIDTH / clean.width))
        clean = clean.resize((MAX_IMAGE_WIDTH, height), Image.Resampling.LANCZOS)
    print(
        f"[IMAGE] {input_format}: {original[0]}x{original[1]} -> "
        f"{cropped[0]}x{cropped[1]} -> {clean.width}x{clean.height}",
        flush=True,
    )
    return clean
