import React from 'react';
import { Globe } from 'lucide-react';

interface LanguageToggleProps {
  language: string;
  setLanguage: (lang: string) => void;
}

const LanguageToggle: React.FC<LanguageToggleProps> = ({ language, setLanguage }) => {
  return (
    <div className="flex items-center gap-2">
      <Globe size={20} className="text-gray-600" />
      <select
        value={language}
        onChange={(e) => setLanguage(e.target.value)}
        className="bg-white border rounded px-2 py-1 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 text-black"
      >
        <option value="en">English</option>
        <option value="hi">हिंदी (Hindi)</option>
        <option value="gu">ગુજરાતી (Gujarati)</option>
      </select>
    </div>
  );
};

export default LanguageToggle;
