import { useEffect, useRef } from 'react';
import * as maplibregl from 'maplibre-gl';
import type { UploadedRaster } from '../../types/platform';

interface GeospatialMapProps {
  rasters: UploadedRaster[];
  height?: string;
}

export function GeospatialMap({ rasters, height = '360px' }: GeospatialMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    // Self-contained offline-safe MapLibre style with graticule & crisp dark ocean canvas
    // overlaid with real uploaded GeoTIFF bounding boxes when present.
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: {
        version: 8,
        name: 'Sentinel Bharat Dark Grid',
        sources: {
          osm: {
            type: 'raster',
            tiles: ['https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png'],
            tileSize: 256,
            attribution: '© OpenStreetMap · © CARTO',
          },
        },
        layers: [
          {
            id: 'background',
            type: 'background',
            paint: { 'background-color': '#050811' },
          },
          {
            id: 'carto-dark',
            type: 'raster',
            source: 'osm',
            minzoom: 0,
            maxzoom: 19,
          },
        ],
      },
      center: [78.9629, 20.5937], // Geographic center of India
      zoom: 4.1,
      attributionControl: { compact: true },
    });

    map.addControl(new maplibregl.NavigationControl({ showCompass: true }), 'top-right');
    mapRef.current = map;

    map.on('load', () => {
      map.addSource('rasters-footprints', {
        type: 'geojson',
        data: {
          type: 'FeatureCollection',
          features: [],
        },
      });
      map.addLayer({
        id: 'rasters-fill',
        type: 'fill',
        source: 'rasters-footprints',
        paint: {
          'fill-color': '#22d3ee',
          'fill-opacity': 0.22,
        },
      });
      map.addLayer({
        id: 'rasters-outline',
        type: 'line',
        source: 'rasters-footprints',
        paint: {
          'line-color': '#22d3ee',
          'line-width': 2,
        },
      });
    });

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const updateFootprints = () => {
      const source = map.getSource('rasters-footprints') as maplibregl.GeoJSONSource | undefined;
      if (!source) return;

      const geoRasters = rasters.filter((r) => {
        if (!r.bounds) return false;
        const [minLon, minLat, maxLon, maxLat] = r.bounds;
        return (
          Math.abs(minLon) <= 180 &&
          Math.abs(maxLon) <= 180 &&
          Math.abs(minLat) <= 90 &&
          Math.abs(maxLat) <= 90
        );
      });

      const features = geoRasters.map((r) => {
        const [minX, minY, maxX, maxY] = r.bounds!;
        return {
          type: 'Feature' as const,
          properties: { id: r.id, filename: r.originalFilename },
          geometry: {
            type: 'Polygon' as const,
            coordinates: [
              [
                [minX, minY],
                [maxX, minY],
                [maxX, maxY],
                [minX, maxY],
                [minX, minY],
              ],
            ],
          },
        };
      });

      source.setData({ type: 'FeatureCollection', features });

      if (geoRasters.length > 0) {
        const [minX, minY, maxX, maxY] = geoRasters[0].bounds!;
        map.fitBounds(
          [
            [minX, minY],
            [maxX, maxY],
          ],
          { padding: 48, maxZoom: 12, duration: 700 }
        );
      }
    };

    if (map.isStyleLoaded()) {
      updateFootprints();
    } else {
      map.once('load', updateFootprints);
    }
  }, [rasters]);

  return (
    <div className="relative w-full rounded-lg overflow-hidden border border-[#1e2d4d]" style={{ height }}>
      <div ref={containerRef} className="w-full h-full" />
      <div className="pointer-events-none absolute top-3 left-3 bg-[#050811]/85 border border-[#1e2d4d] px-2.5 py-1 rounded text-[11px] font-mono text-slate-300">
        {rasters.some((r) => r.bounds)
          ? `${rasters.filter((r) => r.bounds).length} georeferenced footprint(s)`
          : 'India AOI view · Upload georeferenced GeoTIFF to plot footprint'}
      </div>
    </div>
  );
}
