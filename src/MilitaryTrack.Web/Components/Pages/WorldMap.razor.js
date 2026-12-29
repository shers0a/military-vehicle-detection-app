// Draws the world map. Everything it shows is calculated by the server; nothing here counts vehicles.
import "../../lib/leaflet/leaflet.js";

const L = window.leaflet;

/** Vehicles per hectare to colour: one hue, darker = denser. Same steps and opacity as the legend in WorldMap.razor. */
const DENSITY_STEPS = [[12, "#4a1a8c"], [6, "#7c4dbd"], [3, "#a98ad8"], [0, "#d3c3ec"]];
const ARRIVED = "#b91c1c", LEFT = "#1d4ed8", SEEN = "#6b7280";

export async function create(element, tileUrl, attribution) {
    await loadStyles();
    const map = L.map(element, { preferCanvas: true, worldCopyJump: true, minZoom: 2 }).setView([25, 0], 2);
    showBackground(map, tileUrl, attribution);

    const squares = L.layerGroup().addTo(map);
    const movements = L.layerGroup().addTo(map);
    const areas = L.layerGroup().addTo(map);
    L.control.layers(null, { "Density": squares, "Arrived / left": movements }, { collapsed: false }).addTo(map);
    // The map must know when its box changes, for example when the window does.
    const resized = new ResizeObserver(() => map.invalidateSize());
    resized.observe(element);

    return {
        show(state, fit) {
            [squares, movements, areas].forEach(layer => layer.clearLayers());
            state.squares.forEach(s => drawSquare(s).addTo(squares));
            state.movements.forEach(m => drawMovement(m).addTo(movements));
            state.areas.forEach((a, i) => drawArea(a, i + 1, map).addTo(areas));
            if (fit && state.squares.length > 0) {
                map.fitBounds(L.latLngBounds(state.squares.map(s => [[s.south, s.west], [s.north, s.east]]).flat()),
                    { maxZoom: 16, animate: false });
            }
        },
        zoomTo(latitude, longitude) {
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

function drawSquare(s) {
    const fill = s.military > 0 ? DENSITY_STEPS.find(([from]) => s.densityPerHa >= from)[1] : null;
    return L.rectangle([[s.south, s.west], [s.north, s.east]], {
        color: SEEN, weight: 1, opacity: 0.5, fillColor: fill ?? SEEN, fillOpacity: fill ? 0.7 : 0.05,
    }).bindTooltip(lines(
        `${s.military} military vehicles`,
        `${s.densityPerHa.toFixed(1)} per hectare, ${Math.round(s.observedRatio * 100)}% of this square seen`,
        `Photo of ${s.takenOn}`), { sticky: true });
}

function drawMovement(m) {
    // Filled and hollow, so that the two can also be told apart without the colours.
    const style = m.arrived
        ? { color: "#fff", weight: 1.5, fillColor: ARRIVED, fillOpacity: 1 }
        : { color: LEFT, weight: 3, fillColor: "#fff", fillOpacity: 1 };
    return L.circleMarker([m.latitude, m.longitude], { radius: 5, ...style })
        .bindTooltip(lines(`${m.arrived ? "Arrived" : "Left"}: ${m.className}`, `Between ${m.after} and ${m.until}`));
}

function drawArea(a, rank, map) {
    const icon = L.divIcon({ className: "area-marker", html: `<span>${rank}</span>`, iconSize: [28, 28], iconAnchor: [14, 14] });
    return L.marker([a.latitude, a.longitude], { icon, title: `Area ${rank}`, keyboard: true })
        .bindTooltip(lines(a.name ?? `Area ${rank}`, `${a.military} military vehicles in ${a.squareCount} ${a.squareCount === 1 ? "square" : "squares"}`,
            `Up to ${a.peakDensityPerHa.toFixed(1)} per hectare`, `Newest photo: ${a.newest}`))
        .on("click", () => map.setView([a.latitude, a.longitude], 17));
}

/** As text, never as HTML: names come from the user. */
function lines(...texts) {
    const box = document.createElement("div");
    texts.forEach(text => box.append(Object.assign(document.createElement("div"), { textContent: text })));
    return box;
}
