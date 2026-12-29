// Draws the world map. Everything it shows is calculated by the server; nothing here counts vehicles.
import "../../lib/leaflet/leaflet.js";

const L = window.leaflet;

/** Zoomed in, a smooth heatmap; zoomed out, where a yard is only a few pixels wide, circles with the number of vehicles. */
const HEAT_FROM_ZOOM = 15;
/** Every vehicle is spread over this distance: less breaks a yard into spots, more swallows the ground around it. */
const SPREAD_M = 18;
/** The darkest colour, in vehicles per hectare. Fixed, so that a colour means the same everywhere; one vehicle alone is 5. */
const HEAT_TOP = 30;
/** One hue, darker = denser. Same colours as the legend in WorldMap.razor. */
const HEAT = [[211, 195, 236], [169, 138, 216], [124, 77, 189], [74, 26, 140]];
const ARRIVED = "#b91c1c", LEFT = "#1d4ed8", SEEN = "#6b7280";

export async function create(element, tileUrl, attribution) {
    await loadStyles();
    const map = L.map(element, { preferCanvas: true, worldCopyJump: true, minZoom: 2 }).setView([25, 0], 2);
    showBackground(map, tileUrl, attribution);

    const squares = L.layerGroup().addTo(map);
    const movements = L.layerGroup().addTo(map);
    const areas = L.layerGroup();
    const places = L.layerGroup();
    const heat = createHeatmap(map).addTo(map);
    L.control.layers(null, { "Density": heat, "Arrived / left": movements }, { collapsed: false }).addTo(map);
    // The map must know when its box changes, for example when the window does.
    const resized = new ResizeObserver(() => map.invalidateSize());
    resized.observe(element);

    let shown = { squares: [], areas: [], movements: [] };
    const showForZoom = () => {
        const near = map.getZoom() >= HEAT_FROM_ZOOM;
        element.toggleAttribute("data-far", !near);
        near ? areas.addTo(map) : areas.remove();
        near ? places.remove() : places.addTo(map);
        [places, movements].forEach(layer => layer.clearLayers());
        if (near) {
            const radius = Math.min(5, map.getZoom() - HEAT_FROM_ZOOM + 2); // or they would cover the heatmap
            shown.movements.forEach(m => drawMovement(m, radius).addTo(movements));
        } else {
            groupPlaces(shown, map).forEach(p => drawPlace(p, map).addTo(places));
        }
    };
    map.on("zoomend", showForZoom);

    return {
        show(state, fit) {
            shown = state;
            [squares, areas].forEach(layer => layer.clearLayers());
            state.squares.forEach(s => drawSquare(s).addTo(squares));
            state.areas.forEach((a, i) => drawArea(a, i + 1, map).addTo(areas));
            heat.setVehicles(state.vehicles, state.squares);
            if (fit && state.squares.length > 0) {
                map.fitBounds(L.latLngBounds(state.squares.map(s => [[s.south, s.west], [s.north, s.east]]).flat()),
                    { maxZoom: 16, animate: false });
            }
            showForZoom();
        },
        zoomTo(latitude, longitude) {
            element.scrollIntoView({ block: "nearest" });
            map.setView([latitude, longitude], 17, { animate: false });
        },
        dispose() {
            resized.disconnect();
            map.remove();
        },
    };
}

function loadStyles() {
    const id = "leaflet-styles";
    if (document.getElementById(id)) {
        return Promise.resolve();
    }
    return new Promise(done => {
        const link = Object.assign(document.createElement("link"), { id, rel: "stylesheet" });
        link.href = new URL("../../lib/leaflet/leaflet.css", import.meta.url).href;
        link.onload = link.onerror = done;
        document.head.append(link);
    });
}

function showBackground(map, tileUrl, attribution) {
    const notice = L.control({ position: "bottomleft" });
    notice.onAdd = () => Object.assign(L.DomUtil.create("div", "map-notice"),
        { textContent: "The background map could not be loaded. Saved results are still shown." });
    let failing = false;
    const set = failed => {
        if (failed !== failing) {
            failing = failed;
            failed ? notice.addTo(map) : notice.remove();
        }
    };
    L.tileLayer(tileUrl, { maxZoom: 19, attribution })
        .on("tileerror", () => set(true)).on("tileload", () => set(false)).addTo(map);
}

/** Drawn on half the screen's resolution, which is fine for something this smooth. */
const PIXEL = 2;

function createHeatmap(map) {
    const pane = map.createPane("heat");
    pane.style.zIndex = 350; // under the squares and points, so that these stay visible and keep their tooltips
    pane.style.pointerEvents = "none";

    const Heatmap = L.Layer.extend({
        vehicles: [],
        squares: [],
        setVehicles(vehicles, squares) {
            [this.vehicles, this.squares] = [vehicles, squares];
            if (this.canvas) {
                this.draw();
            }
        },
        onAdd() {
            this.canvas = L.DomUtil.create("canvas", "leaflet-zoom-hide", pane);
            map.on("moveend resize", this.draw, this);
            this.draw();
        },
        onRemove() {
            map.off("moveend resize", this.draw, this);
            this.canvas.remove();
            this.canvas = null;
        },
        draw() {
            const size = map.getSize();
            const [width, height] = [Math.ceil(size.x / PIXEL), Math.ceil(size.y / PIXEL)];
            Object.assign(this.canvas, { width, height }); // also clears it
            Object.assign(this.canvas.style, { width: `${width * PIXEL}px`, height: `${height * PIXEL}px` });
            L.DomUtil.setPosition(this.canvas, map.containerPointToLayerPoint([0, 0]));
            if (map.getZoom() < HEAT_FROM_ZOOM || width === 0 || height === 0) {
                return;
            }
            const toCanvas = (latitude, longitude) => map.latLngToContainerPoint([latitude, longitude]).divideBy(PIXEL);
            const metresPerPixel = PIXEL * 40075016.686 * Math.cos(map.getCenter().lat * Math.PI / 180) / (256 * 2 ** map.getZoom());
            const density = spread(this.vehicles.map(v => toCanvas(...v)), width, height, SPREAD_M / metresPerPixel);
            const context = this.canvas.getContext("2d");
            context.putImageData(colour(density, width, height), 0, 0);

            // Not outside the squares. Which part of a square was not seen is not known here: those are dashed.
            context.globalCompositeOperation = "destination-in";
            context.beginPath();
            this.squares.forEach(s => {
                const [from, to] = [toCanvas(s.north, s.west).floor(), toCanvas(s.south, s.east).ceil()];
                if (to.x > 0 && to.y > 0 && from.x < width && from.y < height) {
                    context.rect(from.x, from.y, to.x - from.x, to.y - from.y);
                }
            });
            context.fill();
        },
    });
    return new Heatmap();
}

/** Vehicles per hectare around every pixel: a bell curve per vehicle, added up. */
function spread(points, width, height, sigma) {
    const density = new Float32Array(width * height);
    const reach = Math.ceil(3 * sigma);
    const curve = Float32Array.from({ length: 2 * reach + 1 }, (_, i) => Math.exp(-((i - reach) ** 2) / (2 * sigma ** 2)));
    const peak = 10000 / (2 * Math.PI * SPREAD_M ** 2);
    for (const point of points) {
        const [px, py] = [Math.round(point.x), Math.round(point.y)];
        const [fromX, toX] = [Math.max(0, px - reach), Math.min(width - 1, px + reach)];
        for (let y = Math.max(0, py - reach); y <= Math.min(height - 1, py + reach); y++) {
            const row = peak * curve[y - py + reach];
            for (let x = fromX; x <= toX; x++) {
                density[y * width + x] += row * curve[x - px + reach];
            }
        }
    }
    return density;
}

function colour(density, width, height) {
    const image = new ImageData(width, height);
    density.forEach((value, i) => {
        const strength = Math.min(value / HEAT_TOP, 1);
        if (strength < 0.02) {
            return;
        }
        const step = Math.min(Math.floor(strength * 3), 2), part = strength * 3 - step;
        HEAT[step].forEach((from, c) => image.data[4 * i + c] = from + (HEAT[step + 1][c] - from) * part);
        image.data[4 * i + 3] = 204 * Math.min(strength / 0.3, 1); // a single detection stays faint
    });
    return image;
}

function drawSquare(s) {
    return L.rectangle([[s.south, s.west], [s.north, s.east]], {
        color: SEEN, weight: 1, opacity: 0.5, fillColor: SEEN, fillOpacity: 0.05,
        dashArray: s.observedRatio < 0.99 ? "4 4" : null,
    }).bindTooltip(lines(
        `${vehicles(s.military)} in this square`,
        `${s.densityPerHa.toFixed(1)} per hectare on average, ${Math.round(s.observedRatio * 100)}% of the square seen`,
        `Photo of ${s.takenOn}`), { sticky: true });
}

const LARGEST_CIRCLE = 56;

/** Squares with vehicles that would overlap as circles become one, starting with the fullest. */
function groupPlaces({ squares, areas }, map) {
    const places = [];
    for (const square of squares.filter(s => s.military > 0).sort((a, b) => b.military - a.military)) {
        const at = map.project([(square.north + square.south) / 2, (square.west + square.east) / 2]);
        let place = places.find(p => Math.abs(p.at.x - at.x) < LARGEST_CIRCLE && Math.abs(p.at.y - at.y) < LARGEST_CIRCLE);
        if (!place) {
            place = { at, military: 0, bounds: L.latLngBounds([]), areas: [] };
            places.push(place);
        }
        place.military += square.military;
        place.bounds.extend([square.north, square.west]).extend([square.south, square.east]);
    }
    areas.forEach((area, i) => places.find(p => p.bounds.contains([area.latitude, area.longitude]))?.areas.push({ ...area, rank: i + 1 }));
    return places.map(p => ({ ...p, centre: map.unproject(p.at) }));
}

function drawPlace(p, map) {
    const size = Math.min(24 + 2 * Math.sqrt(p.military), LARGEST_CIRCLE);
    const icon = L.divIcon({ className: `place-marker${p.areas.length > 0 ? "" : " few"}`, html: `${p.military}`, iconSize: [size, size] });
    return L.marker(p.centre, { icon, zIndexOffset: p.military })
        .on("add", label(vehicles(p.military)))
        .bindTooltip(lines(vehicles(p.military),
            ...p.areas.slice(0, 5).map(a => `Area ${a.rank}: ${a.name ?? "no name"}, ${a.military}`),
            ...(p.areas.length > 5 ? [`and ${p.areas.length - 5} more areas`] : [])))
        .on("click", () => map.fitBounds(p.bounds, { maxZoom: 17 }));
}

const vehicles = count => `${count} military ${count === 1 ? "vehicle" : "vehicles"}`;

function drawMovement(m, radius) {
    // Filled and hollow, so that the two can also be told apart without the colours.
    const style = m.arrived
        ? { color: "#fff", weight: 0.3 * radius, fillColor: ARRIVED, fillOpacity: 1 }
        : { color: LEFT, weight: 0.6 * radius, fillColor: "#fff", fillOpacity: 1 };
    return L.circleMarker([m.latitude, m.longitude], { radius, ...style })
        .bindTooltip(lines(`${m.arrived ? "Arrived" : "Left"}: ${m.className}`, `Between ${m.after} and ${m.until}`));
}

/** The number from the list, on the corner of the densest square: in its middle it would hide the vehicles. */
function drawArea(a, rank, map) {
    const icon = L.divIcon({ className: "area-marker", html: `${rank}`, iconSize: [24, 24] });
    return L.marker([a.north, a.west], { icon })
        .on("add", label(`Area ${rank}${a.name ? `: ${a.name}` : ""}`))
        .bindTooltip(lines(a.name ?? `Area ${rank}`, `${vehicles(a.military)} in ${a.squareCount} ${a.squareCount === 1 ? "square" : "squares"}`,
            `Up to ${a.peakDensityPerHa.toFixed(1)} per hectare`, `Newest photo: ${a.newest}`))
        .on("click", () => map.setView([a.latitude, a.longitude], 17));
}

/** For screen readers: Leaflet only names markers that are images. */
const label = text => event => event.target.getElement().setAttribute("aria-label", text);

/** As text, never as HTML: names come from the user. */
function lines(...texts) {
    const box = document.createElement("div");
    texts.forEach(text => box.append(Object.assign(document.createElement("div"), { textContent: text })));
    return box;
}
