#!/usr/bin/env python3
"""Find every ROS 2 bag on the SSD, extract NavSatFix GPS, draw all tracks on a satellite map (read-only on SSD)."""
import os, json, math, yaml
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import NavSatFix

ROOT = "/media/ugrad/Extreme SSD"
OUT = os.path.expanduser("~/calib_work/gps")
SKIP = ("$RECYCLE.BIN", "System Volume Information", "@eaDir", "@tmp")

def find_bags(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP]
        if "metadata.yaml" in files:
            yield d
            dirs[:] = []

def gps_topic_and_storage(bag):
    with open(os.path.join(bag, "metadata.yaml")) as f:
        info = yaml.safe_load(f)["rosbag2_bagfile_information"]
    storage = info.get("storage_identifier", "sqlite3")
    fixes = [t["topic_metadata"]["name"] for t in info.get("topics_with_message_count", [])
             if t["topic_metadata"]["type"] == "sensor_msgs/msg/NavSatFix" and t["message_count"] > 0]
    topic = "/oxts/fix" if "/oxts/fix" in fixes else (fixes[0] if fixes else None)
    return topic, storage

def read_track(bag, topic, storage):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=storage),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    pts = []
    while r.has_next():
        _, data, _ = r.read_next()
        m = deserialize_message(data, NavSatFix)
        if m.status.status >= 0 and math.isfinite(m.latitude) and math.isfinite(m.longitude) \
                and not (m.latitude == 0 and m.longitude == 0):
            pts.append([round(m.latitude, 7), round(m.longitude, 7)])
    return pts

tracks = []
for bag in sorted(find_bags(ROOT)):
    name = os.path.relpath(bag, ROOT)
    try:
        topic, storage = gps_topic_and_storage(bag)
        if not topic:
            print(f"[skip] {name}: no GPS topic"); continue
        print(f"[read] {name}  ({storage}, {topic}) ...", flush=True)
        pts = read_track(bag, topic, storage)
        if not pts:
            print(f"       no valid fixes"); continue
        lats = [p[0] for p in pts]; lons = [p[1] for p in pts]
        print(f"       {len(pts)} fixes | lat {min(lats):.5f}..{max(lats):.5f} | lon {min(lons):.5f}..{max(lons):.5f}")
        tracks.append({"name": name, "pts": pts[::10]})
    except Exception as e:
        print(f"[FAIL] {name}: {e}")

html = """<!doctype html><html><head><meta charset="utf-8"><title>Vehicle GPS tracks</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}</style></head><body><div id="map"></div><script>
const tracks = TRACKS;
const map = L.map('map');
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 21, maxNativeZoom: 19, attribution: 'Esri World Imagery'}).addTo(map);
const colors = ['#ff3b30','#ffcc00','#34c759','#00c7ff','#af52de','#ff9500','#ffffff','#ff2d55','#5ac8fa','#a2845e'];
const overlays = {}; let all = [];
tracks.forEach((t, i) => {
  const line = L.polyline(t.pts, {color: colors[i % colors.length], weight: 4}).bindTooltip(t.name).addTo(map);
  overlays['<span style="color:' + colors[i % colors.length] + '">&#9632;</span> ' + t.name] = line;
  all = all.concat(t.pts);
});
L.control.layers(null, overlays, {collapsed: false}).addTo(map);
if (all.length) map.fitBounds(all); else map.setView([33.948, -83.375], 15);
map.on('click', e => L.popup().setLatLng(e.latlng)
  .setContent(e.latlng.lat.toFixed(7) + ', ' + e.latlng.lng.toFixed(7)).openOn(map));
</script></body></html>"""
path = os.path.join(OUT, "tracks_map.html")
with open(path, "w") as f:
    f.write(html.replace("TRACKS", json.dumps(tracks)))
print(f"\nMap written: {path}")
