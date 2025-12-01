import React, { useState } from 'react';
import { Heart, Activity, User } from 'lucide-react';

const recommendations = {
  general: {
    good: "Air quality is good. Enjoy outdoor activities!",
    moderate: "Air quality is acceptable. Sensitive individuals should consider limiting prolonged outdoor exertion.",
    unhealthy: "Health Alert: Everyone may experience health effects; sensitive groups may experience more serious health effects.",
  },
  asthmatic: {
    good: "It's a great day for you!",
    moderate: "Keep your inhaler handy and monitor your breathing.",
    unhealthy: "Stay indoors. Keep windows closed.",
  },
  jogger: {
    good: "Great weather for a run!",
    moderate: "Consider reducing the intensity or duration of your workout.",
    unhealthy: "Do not jog outdoors. Use a treadmill or exercise indoors.",
  },
  children: {
    good: "Safe for kids to play outside.",
    moderate: "Limit outdoor play time for children.",
    unhealthy: "Keep children indoors. No outdoor play.",
  }
};

import { translations } from '../locales';

interface HealthRecommendationsProps {
  pm25: number;
  lang?: string;
}

const HealthRecommendations: React.FC<HealthRecommendationsProps> = ({ pm25, lang = 'en' }) => {
  const [profile, setProfile] = useState<'general' | 'asthmatic' | 'jogger' | 'children'>('general');
  const t = translations[lang as keyof typeof translations];

  const getStatus = (pm: number) => {
    if (pm <= 30) return 'good';
    if (pm <= 60) return 'moderate';
    return 'unhealthy';
  };

  const status = getStatus(pm25);
  const advice = recommendations[profile][status];

  return (
    <div className="bg-white p-6 rounded-lg shadow-lg">
      <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
        <Heart className="text-red-500" /> {t.healthRecs}
      </h2>

      <div className="flex gap-2 mb-4 flex-wrap">
        <button
          onClick={() => setProfile('general')}
          className={`px-4 py-2 rounded-full flex items-center gap-2 ${profile === 'general' ? 'bg-blue-600 text-white' : 'bg-gray-200'}`}
        >
          <User size={16} /> General
        </button>
        <button
          onClick={() => setProfile('asthmatic')}
          className={`px-4 py-2 rounded-full flex items-center gap-2 ${profile === 'asthmatic' ? 'bg-blue-600 text-white' : 'bg-gray-200'}`}
        >
          <Activity size={16} /> Asthmatic
        </button>
        <button
          onClick={() => setProfile('jogger')}
          className={`px-4 py-2 rounded-full flex items-center gap-2 ${profile === 'jogger' ? 'bg-blue-600 text-white' : 'bg-gray-200'}`}
        >
          <Activity size={16} /> Jogger
        </button>
        <button
          onClick={() => setProfile('children')}
          className={`px-4 py-2 rounded-full flex items-center gap-2 ${profile === 'children' ? 'bg-blue-600 text-white' : 'bg-gray-200'}`}
        >
          <User size={16} /> Children
        </button>
      </div>

      <div className={`p-4 rounded-lg border-l-4 ${status === 'good' ? 'bg-green-50 border-green-500' : status === 'moderate' ? 'bg-yellow-50 border-yellow-500' : 'bg-red-50 border-red-500'}`}>
        <p className="text-lg">{advice}</p>
        <p className="text-sm text-gray-500 mt-2">Current PM2.5: {pm25.toFixed(1)} µg/m³ ({status.toUpperCase()})</p>
      </div>
    </div>
  );
};

export default HealthRecommendations;
