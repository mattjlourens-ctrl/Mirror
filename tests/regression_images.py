"""Deterministic regression images for the image-to-3D generator.

Only image_to_3d/glasses.jpg is a real product photograph. Every other fixture
is either that photo put through a controlled change (background tone, shadow,
compression, perspective, glare, occlusion) or a synthetic drawing. They exercise
specific failure modes; they are not evidence of broad real-world coverage.

Each fixture has an expectation:
  "pair"   -- a usable pair of glasses with two lens openings must be produced
  "frame"  -- a usable frame must be produced; openings may be unresolvable
              (dark lenses), so fewer than two is acceptable
  "reject" -- the generator must refuse with an ImageToMeshError
"""
from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np

REAL_PHOTO = Path(__file__).resolve().parent.parent / "image_to_3d" / "glasses.jpg"


@dataclass(frozen=True)
class Fixture:
    name: str
    expect: str        # "pair", "frame" or "reject"
    description: str
    real: bool         # derived from a real photograph (True) or drawn (False)
    make: object       # () -> BGR or BGRA uint8 array

    def image(self):
        return self.make()

    def encoded(self):
        """PNG bytes, or JPEG bytes for fixtures that test compression."""
        image = self.image()
        if self.name.endswith("_jpeg"):
            ok, data = cv2.imencode(".jpg", image, (cv2.IMWRITE_JPEG_QUALITY, 30))
        else:
            ok, data = cv2.imencode(".png", image)
        assert ok
        return data.tobytes()

    @property
    def suffix(self):
        return ".jpg" if self.name.endswith("_jpeg") else ".png"


def real_photo():
    image = cv2.imread(str(REAL_PHOTO), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(REAL_PHOTO)
    return image


def _multiply(image, background):
    """Put a photo shot on white onto another backdrop: white takes the backdrop's
    tone and dark frame pixels stay dark, as with a real tinted backdrop."""
    return np.clip(image.astype(np.float32) * background / 255.0, 0, 255).astype(np.uint8)


def _light_gray():
    return _multiply(real_photo(), np.array((218, 218, 218), np.float32))


def _off_white():
    return _multiply(real_photo(), np.array((228, 238, 246), np.float32))  # warm, BGR


def _gradient():
    image = real_photo()
    height, width = image.shape[:2]
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    tone = 252 - 52 * (ys / height) - 18 * (xs / width)  # 252 at the top left, ~182 bottom right
    return _multiply(image, tone[..., None])


def _soft_shadow():
    image = real_photo()
    height, width = image.shape[:2]
    shade = np.zeros((height, width), np.float32)
    cv2.ellipse(shade, (width // 2, 560), (430, 38), 0, 0, 360, 1.0, -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 22)
    factor = 1.0 - 0.32 * shade / shade.max()
    return _multiply(image, 255 * factor[..., None])


def _jpeg():
    return real_photo()  # encoded at quality 30 by Fixture.encoded


def _gray_jpeg():
    return _light_gray()


def _dark_shadow():
    """A dense contact shadow that touches the bottom of the frame."""
    image = real_photo().astype(np.float32)
    shade = np.zeros(image.shape[:2], np.float32)
    cv2.ellipse(shade, (512, 545), (450, 45), 0, 0, 360, 1.0, -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 10)
    image *= (1.0 - 0.6 * shade / shade.max())[..., None]
    return np.clip(image, 0, 255).astype(np.uint8)


def _yaw(image, degrees, focal_factor=1.4, fill=(255, 255, 255)):
    """Rotate the (planar) frame about the vertical axis through the image centre."""
    height, width = image.shape[:2]
    focal = focal_factor * width
    cx, cy = width / 2, height / 2
    theta = math.radians(degrees)
    corners = np.array(((0, 0), (width, 0), (width, height), (0, height)), np.float32)
    projected = []
    for x, y in corners:
        X, Y = x - cx, y - cy
        Xr, Zr = X * math.cos(theta), X * math.sin(theta)
        projected.append((focal * Xr / (focal + Zr) + cx, focal * Y / (focal + Zr) + cy))
    matrix = cv2.getPerspectiveTransform(corners, np.array(projected, np.float32))
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def _yaw_20():
    return _yaw(real_photo(), 20)


def _yaw_35():
    return _yaw(real_photo(), 35)


def _three_quarter():
    """A 30 degree view with the near temple running back, as in a 3/4 packshot."""
    image = _yaw(real_photo(), 30)
    # The near (left, larger) end piece is around x=120..135, y=270..300 after the warp.
    cv2.line(image, (128, 285), (20, 250), (12, 12, 12), 16, cv2.LINE_AA)
    return image


def _arms_crossing():
    """A 3/4 packshot with both temples photographed: they run from the end pieces
    down out of the photo, and the near one crosses in front of its lens."""
    image = cv2.copyMakeBorder(real_photo(), 0, 360, 120, 120, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.line(image, (1095, 268), (380, 1127), (18, 18, 18), 24, cv2.LINE_AA)
    cv2.line(image, (160, 272), (230, 1127), (18, 18, 18), 20, cv2.LINE_AA)
    return _yaw(image, 15)


def _yaw_gray_shadow():
    return _yaw(_soft_shadow(), 22, fill=(255, 255, 255))


def _lens_openings(image):
    """The real photo's two lens openings, as a boolean mask (enclosed background)."""
    dark = image.min(axis=2) < 200
    count, labels = cv2.connectedComponents((~dark).astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    sizes = np.bincount(labels.ravel())
    inner = [label for label in range(1, count) if label not in border]
    inner = sorted(inner, key=lambda label: -sizes[label])[:2]
    return np.isin(labels, inner)


def _tinted(factor, glare=False):
    """The real frame with tinted lenses: light through the lens is multiplied by
    `factor`, so whatever is behind it (the temples) shows through, darker."""
    image = real_photo().astype(np.float32)
    lenses = cv2.GaussianBlur(_lens_openings(real_photo()).astype(np.float32), (0, 0), 1.0)
    factor = np.broadcast_to(np.asarray(factor, np.float32), (3,))  # BGR, or one value for grey
    image *= 1.0 - (1.0 - factor) * lenses[..., None]
    if glare:  # soft studio reflections across both lenses
        streak = np.zeros(lenses.shape, np.float32)
        for x0 in (190, 680):
            cv2.ellipse(streak, (x0, 330), (55, 18), -30, 0, 360, 1.0, -1)
        streak = cv2.GaussianBlur(streak, (0, 0), 6) * lenses
        image += 70 * streak[..., None]
    return np.clip(image, 0, 255).astype(np.uint8)


def _tight(image):
    """Cropped to the frame, as many stores do: it touches every edge of the photo."""
    return image[229:538, 44:980].copy()  # touches all four edges, over ~26% of the border


def _tight_crop():
    return _tight(real_photo())


def _tinted_tight():
    return _tight(_tinted(0.3))


def _tinted_light():
    return _tinted(0.55)


def _tinted_brown():
    return _tinted((0.12, 0.25, 0.45))  # BGR: passes red, blocks blue


def _tinted_gray():
    return _tinted(0.3)


def _tinted_near_black():
    return _tinted(0.12)


def _tinted_glare():
    return _tinted(0.3, glare=True)


def _tinted_yaw():
    return _yaw(_tinted(0.3), 25)


def _lens_glare():
    """Light grey reflections across both clear lenses, as from studio softboxes."""
    image = real_photo().astype(np.float32)
    height, width = image.shape[:2]
    glare = np.zeros((height, width), np.float32)
    for x0 in (160, 650):
        pts = np.array(((x0, 290), (x0 + 120, 290), (x0 + 40, 500), (x0 - 80, 500)), np.int32)
        cv2.fillPoly(glare, [pts], 1.0)
    glare = cv2.GaussianBlur(glare, (0, 0), 9)
    image *= (1.0 - 0.16 * glare)[..., None]  # down to about 214 on white
    return np.clip(image, 0, 255).astype(np.uint8)


def _occluded():
    """A grey price tag hanging over the right temple end."""
    image = real_photo()
    cv2.rectangle(image, (900, 300), (1010, 420), (150, 150, 150), -1)
    cv2.line(image, (950, 300), (950, 255), (90, 90, 90), 3)
    return image


def _transparent_background():
    """BGRA with alpha from the photo's darkness, colour kept (a cut-out packshot)."""
    image = real_photo()
    darkness = 255 - image.min(axis=2).astype(np.float32)
    alpha = np.clip(darkness * 4, 0, 255).astype(np.uint8)
    out = np.dstack((image, alpha))
    out[alpha == 0, :3] = 0  # colour under transparent pixels is meaningless; make it misleading
    return out


# ---- Drawn fixtures ------------------------------------------------------------

def _lens_outline(center, half_size, segments=96, exponent=0.6):
    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    x = center[0] + half_size[0] * np.sign(np.cos(angles)) * np.abs(np.cos(angles)) ** exponent
    y = center[1] + half_size[1] * np.sign(np.sin(angles)) * np.abs(np.sin(angles)) ** exponent
    return np.round(np.stack((x, y), axis=1)).astype(np.int32)


def _drawn(rim_color, rim_px, lens_fill=None, background=(255, 255, 255), pads=False,
           size=(420, 1000)):
    image = np.full((*size, 3), background, np.uint8)
    centers = ((300, 210), (700, 210))
    for center in centers:
        outline = _lens_outline(center, (165, 120))
        if lens_fill is not None:
            cv2.fillPoly(image, [outline], lens_fill, cv2.LINE_AA)
        cv2.polylines(image, [outline], True, rim_color, rim_px, cv2.LINE_AA)
    cv2.ellipse(image, (500, 175), (38, 22), 0, 180, 360, rim_color, max(3, rim_px), cv2.LINE_AA)
    cv2.line(image, (136, 150), (96, 135), rim_color, max(4, rim_px), cv2.LINE_AA)
    cv2.line(image, (864, 150), (904, 135), rim_color, max(4, rim_px), cv2.LINE_AA)
    if pads:
        for x in (452, 548):
            cv2.ellipse(image, (x, 255), (9, 16), 0, 0, 360, (200, 205, 205), -1, cv2.LINE_AA)
    return image


def _thin_metal():
    # Gold wire rims, 4 px, with nose pads; a light mid-tone frame on white.
    return _drawn((70, 165, 205), 4, pads=True)


def _translucent():
    # Clear acetate: a light grey-brown rim that is only ~55 levels darker than white.
    image = _drawn((175, 190, 205), 22)
    return cv2.GaussianBlur(image, (3, 3), 0)


def _sunglasses():
    # Dark tinted lenses inside a black frame: the lenses are not openings.
    return _drawn((25, 25, 25), 20, lens_fill=(70, 62, 58))


def _frontal_black_drawn():
    return _drawn((28, 26, 26), 20)


def _unrelated_shapes():
    image = np.full((480, 640, 3), 255, np.uint8)
    cv2.circle(image, (320, 240), 150, (40, 90, 200), -1)
    cv2.rectangle(image, (60, 60), (180, 400), (60, 60, 60), -1)
    return image


def _unrelated_scene():
    """A busy, non-white photo-like scene: smooth colour field with texture."""
    rng = np.random.default_rng(7)
    ys, xs = np.mgrid[0:480, 0:640].astype(np.float32)
    base = np.stack((90 + 60 * np.sin(xs / 50), 120 + 50 * np.cos(ys / 40), 80 + 0.2 * xs), axis=2)
    noise = rng.normal(0, 12, base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _blank():
    return np.full((300, 600, 3), 252, np.uint8)


def _single_lens():
    """A monocle-like single ring: not a pair."""
    image = np.full((400, 800, 3), 255, np.uint8)
    cv2.polylines(image, [_lens_outline((400, 200), (160, 120))], True, (30, 30, 30), 18, cv2.LINE_AA)
    return image


def _roll(image, degrees, fill=(255, 255, 255)):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def _roll_and_yaw():
    return _roll(_yaw(real_photo(), 18), 7)


def _yaw_gradient():
    return _yaw(_gradient(), 25, fill=(200, 200, 200))


def _thin_metal_gray_shadow():
    image = _drawn((70, 165, 205), 4, pads=True).astype(np.float32)
    shade = np.zeros(image.shape[:2], np.float32)
    cv2.ellipse(shade, (500, 360), (380, 22), 0, 0, 360, 1.0, -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 14)
    image *= (225 / 255) * (1.0 - 0.25 * shade / shade.max())[..., None]
    return np.clip(image, 0, 255).astype(np.uint8)


def _sunglasses_matching():
    # Lenses the same colour as the frame: no evidence of where the lenses are.
    return _drawn((25, 25, 25), 20, lens_fill=(25, 25, 25))


def _translucent_gray():
    return _multiply(_translucent(), np.array((222, 222, 222), np.float32))


FIXTURES = (
    Fixture("real_frontal", "pair", "Real black acetate packshot on white", True, real_photo),
    Fixture("real_jpeg", "pair", "Real photo re-encoded at JPEG quality 30", True, _jpeg),
    Fixture("real_light_gray", "pair", "Real photo on a light-grey (218) backdrop", True, _light_gray),
    Fixture("real_light_gray_jpeg", "pair", "Light-grey backdrop at JPEG quality 30", True, _gray_jpeg),
    Fixture("real_off_white", "pair", "Real photo on a warm off-white backdrop", True, _off_white),
    Fixture("real_gradient", "pair", "Real photo on a 252->182 backdrop gradient", True, _gradient),
    Fixture("real_soft_shadow", "pair", "Real photo with a soft drop shadow under the frame", True,
            _soft_shadow),
    Fixture("real_dark_shadow", "pair", "Real photo with a dense contact shadow joined to the frame",
            True, _dark_shadow),
    Fixture("real_lens_glare", "pair", "Real photo with grey reflections across both lenses", True,
            _lens_glare),
    Fixture("real_transparent_bg", "pair", "Real photo cut out onto a transparent background", True,
            _transparent_background),
    Fixture("real_yaw_20", "pair", "Real photo, perspective-rotated 20 degrees", True, _yaw_20),
    Fixture("real_yaw_35", "pair", "Real photo, perspective-rotated 35 degrees", True, _yaw_35),
    Fixture("real_three_quarter", "pair", "30 degree view with a visible near temple", True,
            _three_quarter),
    Fixture("real_yaw_shadow", "pair", "22 degree view with a soft shadow", True, _yaw_gray_shadow),
    Fixture("real_occluded", "pair", "Real photo with a price tag over one end piece", True, _occluded),
    Fixture("drawn_frontal_black", "pair", "Drawn black frame on white", False, _frontal_black_drawn),
    Fixture("drawn_thin_metal", "pair", "Drawn 4 px gold wire frame with nose pads", False, _thin_metal),
    Fixture("drawn_translucent", "pair", "Drawn pale translucent acetate frame", False, _translucent),
    Fixture("drawn_sunglasses", "frame", "Drawn black frame with dark tinted lenses", False, _sunglasses),
    Fixture("real_roll_yaw", "pair", "18 degree yaw plus 7 degree roll", True, _roll_and_yaw),
    Fixture("real_yaw_gradient", "pair", "25 degree view on a grey gradient backdrop", True,
            _yaw_gradient),
    Fixture("drawn_thin_metal_gray_shadow", "pair", "Thin gold wire on grey with a soft shadow", False,
            _thin_metal_gray_shadow),
    Fixture("drawn_translucent_gray", "pair", "Pale translucent frame on a grey backdrop", False,
            _translucent_gray),
    Fixture("real_tinted_gray", "pair", "Real frame with dark grey tinted lenses (temples show through)",
            True, _tinted_gray),
    Fixture("real_tinted_near_black", "pair", "Real frame with nearly black lenses", True,
            _tinted_near_black),
    Fixture("real_tight_crop", "pair", "Cropped to the frame: touches every edge", True, _tight_crop),
    Fixture("real_tinted_tight", "pair", "Dark lenses, cropped to the frame", True, _tinted_tight),
    Fixture("real_tinted_light", "pair", "Real frame with light grey tinted lenses", True, _tinted_light),
    Fixture("real_tinted_brown", "pair", "Real frame with brown tinted lenses", True, _tinted_brown),
    Fixture("real_tinted_glare", "pair", "Dark grey lenses with soft reflections", True, _tinted_glare),
    Fixture("real_tinted_yaw", "pair", "Dark grey lenses, 25 degree view", True, _tinted_yaw),
    Fixture("real_arms_crossing", "pair", "Both temples photographed, one crossing a lens", True,
            _arms_crossing),
    Fixture("drawn_sunglasses_matching", "reject",
            "Sunglasses whose lenses match the frame colour: openings can't be resolved", False,
            _sunglasses_matching),
    Fixture("unrelated_shapes", "reject", "A circle and a bar on white", False, _unrelated_shapes),
    Fixture("unrelated_scene", "reject", "A busy coloured scene, no glasses", False, _unrelated_scene),
    Fixture("blank", "reject", "A blank off-white image", False, _blank),
    Fixture("single_ring", "reject", "One ring, not a pair of glasses", False, _single_lens),
)


def write_fixtures(directory):
    """Write every fixture to `directory`; returns {name: path}."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for fixture in FIXTURES:
        path = directory / f"{fixture.name}{fixture.suffix}"
        path.write_bytes(fixture.encoded())
        paths[fixture.name] = path
    return paths
