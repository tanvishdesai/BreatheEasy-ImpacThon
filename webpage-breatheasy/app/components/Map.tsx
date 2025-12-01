'use client';

import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import { useEffect } from 'react';

// Fix for Leaflet default icon issues in Next.js
import L from 'leaflet';
// delete L.Icon.Default.prototype._getIconUrl;
// L.Icon.Default.mergeOptions({
//   iconRetinaUrl: require('leaflet/dist/images/marker-icon-2x.png'),
//   iconUrl: require('leaflet/dist/images/marker-icon.png'),
//   shadowUrl: require('leaflet/dist/images/marker-shadow.png'),
// });


interface DataPoint {
  latitude: number;
  longitude: number;
  corrected_pm25: number;
  [key: string]: any;
}

interface MapProps {
  data: DataPoint[];
}

const getColor = (val: number) => {
  if (val <= 50) return 'green';
  if (val <= 100) return 'yellow';
  if (val <= 150) return 'orange';
  if (val <= 250) return 'red';
  return 'purple';
};

function ChangeView({ center }: { center: [number, number] }) {
  const map = useMap();
  map.setView(center);
  return null;
}

export default function Map({ data }: MapProps) {
  const defaultCenter: [number, number] = [28.6, 77.2]; // Default to Delhi region approx
  const center = data.length > 0
    ? [data.reduce((sum, p) => sum + p.latitude, 0) / data.length, data.reduce((sum, p) => sum + p.longitude, 0) / data.length] as [number, number]
    : defaultCenter;

  return (
    <MapContainer center={center} zoom={9} scrollWheelZoom={true} style={{ height: '100%', width: '100%' }}>
      <ChangeView center={center} />
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      {data.map((point, idx) => (
        <CircleMarker
          key={idx}
          center={[point.latitude, point.longitude]}
          pathOptions={{ color: getColor(point.corrected_pm25), fillColor: getColor(point.corrected_pm25), fillOpacity: 0.7 }}
          radius={10}
        >
          <Popup>
            <div>
              <p className="font-bold">PM2.5: {point.corrected_pm25.toFixed(1)}</p>
              <p>Lat: {point.latitude.toFixed(2)}</p>
              <p>Lon: {point.longitude.toFixed(2)}</p>
            </div>
          </Popup>
        </CircleMarker>
      ))}
    </MapContainer>
  );
}
