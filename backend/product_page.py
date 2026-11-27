"""Finding product photos on a retailer's page with standard HTML metadata.

Sources, most trusted first: schema.org Product data (JSON-LD), Open Graph and
Twitter card images, <link rel="image_src">, <img> elements, and finally image
URLs embedded in the page's scripts, which is where pages rendered with
JavaScript keep them. Obvious non-product images (logos, icons, payment
badges...) are skipped by name.

A product page often lists every colour variant in its JSON-LD (a
ProductGroup with hasVariant), while the page itself shows one. The variant
the page is about is found from the JSON-LD offer or product URL matching the
page (or its canonical / og:url), its SKU in the URL path, or a ?variant=
parameter. Its photos, and the page's og:image, come first; photos of other
variants last. Within a group, photos named as front views come first.
"""
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from backend.errors import AccessRestricted, FetchFailed

PRIORITY = {"json-ld": 0, "open-graph": 1, "twitter": 2, "link": 2, "img": 3, "embedded": 4}
SKIP_WORDS = re.compile(
    r"logo|icon|sprite|favicon|badge|payment|paypal|klarna|visa|mastercard|flag|avatar|"
    r"rating|stars?\b|banner|placeholder|spinner|loading|pixel|tracking|social|facebook|"
    r"instagram|pinterest|twitter|youtube|tiktok|qr[-_]?code|blank|spacer|swatch",
    re.IGNORECASE)
FRONT_WORDS = re.compile(r"front|frontal|\bfr\b|_f\.|-f\.|main|primary|hero", re.IGNORECASE)
IMAGE_EXTENSIONS = re.compile(r"\.(svg|gif|ico)(\?|$)", re.IGNORECASE)
MIN_DECLARED_SIDE = 150
# Absolute image URLs inside inline scripts or JSON, possibly with JSON escapes.
EMBEDDED_IMAGE_URL = re.compile(r'''https?:(?:\\?/){2}[^\s"'<>()]+?\.(?:jpe?g|png|webp)(?:\?[^\s"'<>()]*)?''',
                                re.IGNORECASE)



SELECTED, UNKNOWN, OTHER_VARIANT = 0, 1, 2
MIN_SKU_LENGTH = 4  # shorter identifiers match file names by accident


@dataclass(frozen=True)
class ImageReference:
    url: str
    source: str   # json-ld, open-graph, twitter, link, img or embedded
    order: int    # position on the page
    front_hint: bool
    variant: int = UNKNOWN  # SELECTED: the variant the page shows; OTHER_VARIANT: a different one


def _largest_from_srcset(srcset):
    best, best_width = None, -1
    for entry in srcset.split(","):
        pieces = entry.strip().split()
        if not pieces:
            continue
        width = 0
        if len(pieces) > 1 and pieces[1].endswith(("w", "x")):
            try:
                width = float(pieces[1][:-1]) * (1 if pieces[1].endswith("w") else 1000)
            except ValueError:
                width = 0
        if width > best_width:
            best, best_width = pieces[0], width
    return best


@dataclass
class _Product:
    """One schema.org Product (or variant) from JSON-LD: its identifiers and photos."""
    images: list
    skus: set
    urls: set


def _strings(value):
    values = value if isinstance(value, list) else [value]
    return [str(item) for item in values if isinstance(item, (str, int)) and str(item).strip()]


def _json_ld_products(node, found):
    """Collect schema.org Product, ProductGroup and their variants, in page order."""
    if isinstance(node, list):
        for item in node:
            _json_ld_products(item, found)
        return
    if not isinstance(node, dict):
        return
    types = node.get("@type", [])
    types = types if isinstance(types, list) else [types]
    if any(str(kind) in ("Product", "ProductGroup", "IndividualProduct") for kind in types):
        images = []
        raw = node.get("image", [])
        for image in raw if isinstance(raw, list) else [raw]:
            if isinstance(image, str):
                images.append(image)
            elif isinstance(image, dict):
                url = image.get("contentUrl") or image.get("url")
                if isinstance(url, str):
                    images.append(url)
        skus = {sku for key in ("sku", "productID", "mpn", "gtin", "gtin13", "gtin12")
                for sku in _strings(node.get(key))}
        urls = set(_strings(node.get("url")) + _strings(node.get("@id")))
        offers = node.get("offers", [])
        for offer in offers if isinstance(offers, list) else [offers]:
            if isinstance(offer, dict):
                urls.update(_strings(offer.get("url")))
                skus.update(_strings(offer.get("sku")))
        found.append(_Product(images, skus, urls))
    for key in ("@graph", "hasVariant", "mainEntity", "itemListElement"):
        if key in node:
            _json_ld_products(node[key], found)


def _json_ld_images(node, found):
    """Collect image URLs of schema.org Product (or ProductGroup) objects."""
    products = []
    _json_ld_products(node, products)
    for product in products:
        found.extend(product.images)


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.base = None
        self.found = []          # (source, url, hint text)
        self.products = []       # _Product per JSON-LD product or variant
        self.page_urls = []      # canonical and og:url
        self._json_ld = None     # text of the <script type="application/ld+json"> being read

    def handle_starttag(self, tag, attrs):
        attrs = {name.lower(): (value or "") for name, value in attrs}
        if tag == "base" and attrs.get("href") and self.base is None:
            self.base = attrs["href"]
        elif tag == "meta":
            key = (attrs.get("property") or attrs.get("name") or "").lower()
            content = attrs.get("content", "")
            if key in ("og:image", "og:image:url", "og:image:secure_url"):
                self.found.append(("open-graph", content, ""))
            elif key == "og:url" and content:
                self.page_urls.append(content)
            elif key in ("twitter:image", "twitter:image:src"):
                self.found.append(("twitter", content, ""))
        elif tag == "link" and "image_src" in attrs.get("rel", "").lower().split():
            self.found.append(("link", attrs.get("href", ""), ""))
        elif tag == "link" and "canonical" in attrs.get("rel", "").lower().split() and attrs.get("href"):
            self.page_urls.append(attrs["href"])
        elif tag == "script" and attrs.get("type", "").lower() == "application/ld+json":
            self._json_ld = []
        elif tag == "img":
            hint = " ".join(attrs.get(name, "") for name in ("alt", "class", "id", "title"))
            for size in ("width", "height"):
                if attrs.get(size, "").isdigit() and int(attrs[size]) < MIN_DECLARED_SIDE:
                    return
            url = (attrs.get("data-zoom-image") or attrs.get("data-large_image")
                   or (_largest_from_srcset(attrs["srcset"]) if attrs.get("srcset") else None)
                   or (_largest_from_srcset(attrs["data-srcset"]) if attrs.get("data-srcset") else None)
                   or attrs.get("data-src") or attrs.get("src", ""))
            self.found.append(("img", url, hint))

    def handle_data(self, data):
        if self._json_ld is not None:
            self._json_ld.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._json_ld is not None:
            text, self._json_ld = "".join(self._json_ld), None
            try:
                products = []
                _json_ld_products(json.loads(text), products)
            except (ValueError, RecursionError):
                return
            self.products.extend(products)
            self.found.extend(("json-ld", url, "") for product in products for url in product.images)


def find_product_images(html, page_url, limit):
    """Up to `limit` likely product photos, best first."""
    collector = _Collector()
    try:
        collector.feed(html)
        collector.close()
    except Exception:  # html.parser is lenient, but never let a bad page crash a request
        pass
    base = urljoin(page_url, collector.base) if collector.base else page_url
    found = collector.found + [("embedded", _unescape(match), "") for match in EMBEDDED_IMAGE_URL.findall(html)]
    absolute = lambda raw: _normalise(urljoin(base, raw.strip()))
    selected, others = _variants(collector, page_url, absolute)
    several = sum(1 for product in collector.products if product.images) > 1
    selected_paths = {urlsplit(url).path for url in selected.images} if selected else set()
    other_paths = {urlsplit(url).path for product in others for url in product.images} - selected_paths
    selected_skus = {sku for sku in (selected.skus if selected else ()) if len(sku) >= MIN_SKU_LENGTH}
    other_skus = {sku for product in others for sku in product.skus if len(sku) >= MIN_SKU_LENGTH} - selected_skus

    references, by_path = [], {}
    for order, (source, raw, hint) in enumerate(found):
        raw = raw.strip()
        if not raw or raw.startswith("data:"):
            continue
        url = absolute(raw)
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            continue
        if IMAGE_EXTENSIONS.search(parts.path) or SKIP_WORDS.search(parts.path + " " + hint):
            continue
        name = parts.path.rsplit("/", 1)[-1]
        if (source == "open-graph" and several) or parts.path in selected_paths or _names_sku(name, selected_skus):
            # Among several variants, og:image is the one the page itself chose to show.
            variant = SELECTED
        elif parts.path in other_paths or _names_sku(name, other_skus):
            variant = OTHER_VARIANT
        else:
            variant = UNKNOWN
        reference = ImageReference(url, source, order, bool(FRONT_WORDS.search(parts.path + " " + hint)), variant)
        key = (parts.netloc, parts.path)
        if key in by_path:
            # One photo at several sizes (a ?resize= query): one entry with the
            # strongest evidence of any copy, fetched without the resize query
            # when the page also links it that way.
            index = by_path[key]
            kept = references[index]
            references[index] = ImageReference(
                url if urlsplit(kept.url).query and not parts.query else kept.url,
                min(kept.source, source, key=PRIORITY.get), kept.order,
                kept.front_hint or reference.front_hint, min(kept.variant, variant))
            continue
        by_path[key] = len(references)
        references.append(reference)

    references.sort(key=lambda ref: (ref.variant, not ref.front_hint, PRIORITY[ref.source], ref.order))
    return references[:limit]


def _normalise(url):
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def _same_page(first, second):
    a, b = urlsplit(first), urlsplit(second)
    return a.netloc.lower().removeprefix("www.") == b.netloc.lower().removeprefix("www.") \
        and a.path.rstrip("/") == b.path.rstrip("/")


def _names_sku(name, skus):
    """The file name contains one of the identifiers as a whole token."""
    return any(re.search(rf"(?<![0-9A-Za-z]){re.escape(sku)}(?![0-9A-Za-z])", name) for sku in skus)


def _variants(collector, page_url, absolute):
    """(the JSON-LD product the page shows or None, the other products with images)."""
    pages = [page_url] + [absolute(url) for url in collector.page_urls]
    query = parse_qs(urlsplit(page_url).query)
    wanted = set(query.get("variant", []) + query.get("sku", []))
    segments = {segment for page in pages for segment in urlsplit(page).path.split("/") if segment}

    def shows(product):
        variants = {value for url in product.urls for value in parse_qs(urlsplit(url).query).get("variant", [])}
        if wanted & (product.skus | variants):
            return 3  # the page URL names this variant
        if any(_same_page(absolute(url), page) for url in product.urls for page in pages) \
                and not (variants and not wanted & variants):
            return 2  # this variant's own URL is the page
        if {sku for sku in product.skus if len(sku) >= MIN_SKU_LENGTH} & segments:
            return 1  # its SKU is a segment of the page URL
        return 0

    # Only a product that is one of several (a variant) can be "the" one; a page
    # with a single product needs no choice.
    leaves = [product for product in collector.products if product.images]
    if len(leaves) < 2:
        return None, []
    ranked = sorted(leaves, key=lambda product: -shows(product))
    if shows(ranked[0]) == 0 or (len(ranked) > 1 and shows(ranked[1]) == shows(ranked[0])):
        return None, []  # no single variant is identified; don't guess
    return ranked[0], [product for product in leaves if product is not ranked[0]]


def _unescape(url):
    """Undo JSON string escaping in a URL found in script text."""
    url = url.replace("\\/", "/")
    url = re.sub(r"\\u([0-9a-fA-F]{4})", lambda match: chr(int(match.group(1), 16)), url)
    return url.rstrip("\\")


def check_robots(fetcher, page_url, user_agent):
    """Raise AccessRestricted if the site's robots.txt disallows fetching the page."""
    parts = urlsplit(page_url)
    robots_url = urlunsplit((parts.scheme, parts.netloc, "/robots.txt", "", ""))
    try:
        result = fetcher.get(robots_url, max_bytes=512 * 1024, accept="text/plain")
    except FetchFailed as error:
        if error.code == "too_large":
            return  # an unreadable robots.txt is treated like a missing one
        raise
    restricted = AccessRestricted(
        "This store doesn't allow automatic access to its pages. Save the product photo and upload it instead.")
    if result.status in (401, 403):
        raise restricted
    if result.status >= 500:
        raise FetchFailed("The store's website isn't responding right now. Try again later, or upload a photo.",
                          code="unreachable")
    if result.status != 200:
        return  # no robots.txt: everything is allowed
    parser = RobotFileParser()
    parser.parse(result.body.decode("utf-8", "replace").splitlines())
    token = user_agent.split("/", 1)[0]
    if not parser.can_fetch(token, page_url):
        raise restricted
