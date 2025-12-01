import React, { useState } from 'react';
import { Settings, Play, Database, RefreshCw } from 'lucide-react';
import { translations } from '../locales';

interface ModelManagerProps {
    lang?: string;
}

const ModelManager: React.FC<ModelManagerProps> = ({ lang = 'en' }) => {
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState('');
  const [metrics, setMetrics] = useState<any>(null);
  const t = translations[lang as keyof typeof translations];

  const runPreprocessing = async () => {
    setLoading(true);
    setMessage('Running preprocessing... This may take a while.');
    try {
      const res = await fetch('/api/run-preprocessing', { method: 'POST' });
      const data = await res.json();
      if (data.status === 'success') {
        setMessage('Preprocessing completed successfully!');
      } else {
        setMessage(`Error: ${data.message}`);
      }
    } catch (e) {
      setMessage('Error connecting to server.');
    }
    setLoading(false);
  };

  const runTraining = async () => {
    setLoading(true);
    setMessage('Training model... This may take a while.');
    try {
      const res = await fetch('/api/run-training', { method: 'POST' });
      const data = await res.json();
      if (data.status === 'success') {
        setMessage('Training completed!');
        setMetrics(data.metrics);
      } else {
        setMessage(`Error: ${data.message}`);
      }
    } catch (e) {
      setMessage('Error connecting to server.');
    }
    setLoading(false);
  };

  const fetchMetrics = async () => {
      try {
          const res = await fetch('/api/metrics');
          const data = await res.json();
          if (!data.error) {
              setMetrics(data);
          }
      } catch (e) {
          console.error("Failed to fetch metrics");
      }
  };

  React.useEffect(() => {
      fetchMetrics();
  }, []);

  return (
    <div className="bg-white p-6 rounded-lg shadow-lg">
      <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
        <Settings className="text-gray-700" /> {t.modelManagement}
      </h2>

      <div className="flex gap-4 mb-4 flex-wrap">
        <button
          onClick={runPreprocessing}
          disabled={loading}
          className="bg-indigo-600 hover:bg-indigo-700 text-white px-4 py-2 rounded flex items-center gap-2 disabled:opacity-50 text-sm"
        >
          <Database size={16} /> {t.runPreprocessing}
        </button>
        <button
          onClick={runTraining}
          disabled={loading}
          className="bg-green-600 hover:bg-green-700 text-white px-4 py-2 rounded flex items-center gap-2 disabled:opacity-50 text-sm"
        >
          <Play size={16} /> {t.trainModel}
        </button>
      </div>

      {loading && <p className="text-blue-600 animate-pulse">Processing...</p>}
      {message && <p className="text-sm text-gray-700 mt-2">{message}</p>}

      {metrics && (
        <div className="mt-4 p-4 bg-gray-50 rounded border">
          <h3 className="font-bold text-lg mb-2 flex items-center gap-2">
              <ActivityIcon /> Model Metrics
          </h3>
          <div className="grid grid-cols-2 gap-4">
            <div className="text-center p-2 bg-white rounded shadow-sm">
                <div className="text-sm text-gray-500">MAE</div>
                <div className="text-xl font-bold text-blue-600">{metrics.mae.toFixed(3)}</div>
            </div>
            <div className="text-center p-2 bg-white rounded shadow-sm">
                <div className="text-sm text-gray-500">RMSE</div>
                <div className="text-xl font-bold text-purple-600">{metrics.rmse.toFixed(3)}</div>
            </div>
          </div>
          <p className="text-xs text-gray-400 mt-2 text-right">Last trained: {new Date(metrics.timestamp).toLocaleString()}</p>
        </div>
      )}
    </div>
  );
};

const ActivityIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
)

export default ModelManager;
