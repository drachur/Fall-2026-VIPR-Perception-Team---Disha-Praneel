import json
b = json.load(open('lidar_bev.json'))['bounds']
html = f'''<!doctype html><html><head><meta charset="utf-8"><title>LiDAR overlay</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{{height:100%;margin:0}} #ui{{position:absolute;top:10px;right:10px;z-index:1000;background:#fff;padding:8px;font:14px sans-serif}}</style>
</head><body><div id="map"></div>
<div id="ui">LiDAR opacity <input id="op" type="range" min="0" max="1" step="0.05" value="0.8"><br><span id="ll">click map for lat/lon</span></div>
<script>
var map = L.map('map', {{maxZoom: 23}}).setView([33.94754, -83.37636], 19);
var cur = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{maxZoom: 23, maxNativeZoom: 19}}).addTo(map);
var wb = L.tileLayer('https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/56102/{{z}}/{{y}}/{{x}}', {{maxZoom: 23, maxNativeZoom: 19}});
var lid = L.imageOverlay('lidar_bev.png', {json.dumps(b)}, {{opacity: 0.8}}).addTo(map);
L.control.layers({{'Current imagery': cur, 'Wayback 2023-12-07': wb}}, {{'LiDAR intensity': lid}}).addTo(map);
document.getElementById('op').oninput = e => lid.setOpacity(+e.target.value);
map.on('click', e => document.getElementById('ll').textContent = e.latlng.lat.toFixed(8) + ', ' + e.latlng.lng.toFixed(8));
</script></body></html>'''
open('lidar_view.html', 'w').write(html)
print('wrote lidar_view.html')
