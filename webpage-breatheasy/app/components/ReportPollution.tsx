import React, { useState } from 'react';
import { Camera, Send } from 'lucide-react';
import { translations } from '../locales';

interface ReportPollutionProps {
    lang?: string;
}

const ReportPollution: React.FC<ReportPollutionProps> = ({ lang = 'en' }) => {
  const [desc, setDesc] = useState('');
  const [submitted, setSubmitted] = useState(false);
  const t = translations[lang as keyof typeof translations];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!desc) return;

    try {
        await fetch('/api/report', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                description: desc,
                timestamp: new Date().toISOString(),
                location: "User Location" // Mocked for now
            })
        });
        setSubmitted(true);
        setTimeout(() => setSubmitted(false), 3000);
        setDesc('');
    } catch (e) {
        alert("Failed to submit report");
    }
  };

  return (
    <div className="bg-white p-6 rounded-lg shadow-lg">
      <h2 className="text-2xl font-bold mb-4 flex items-center gap-2">
        <Camera className="text-gray-700" /> {t.reportPollution}
      </h2>
      <p className="text-gray-600 mb-4 text-sm">Help verify data by reporting local pollution sources (fires, traffic, etc.).</p>

      <form onSubmit={handleSubmit} className="flex flex-col gap-3">
        <textarea
          value={desc}
          onChange={(e) => setDesc(e.target.value)}
          placeholder={t.describe}
          className="w-full border rounded p-2 text-black"
          rows={3}
        />
        <button
          type="submit"
          className="bg-red-600 hover:bg-red-700 text-white py-2 rounded flex justify-center items-center gap-2"
        >
          <Send size={16} /> {t.submitReport}
        </button>
      </form>

      {submitted && <p className="text-green-600 mt-2 text-center">Thank you! Your report has been logged.</p>}
    </div>
  );
};

export default ReportPollution;
