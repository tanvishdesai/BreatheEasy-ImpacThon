import React from 'react';
import { Volume2 } from 'lucide-react';

interface VoiceAssistantProps {
  text: string;
  lang: string;
}

const VoiceAssistant: React.FC<VoiceAssistantProps> = ({ text, lang }) => {
  const speak = () => {
    if ('speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(text);
      // Map lang codes to speech synthesis codes if needed
      // en -> en-US, hi -> hi-IN
      if (lang === 'hi') utterance.lang = 'hi-IN';
      else if (lang === 'gu') utterance.lang = 'gu-IN'; // Might not be supported everywhere
      else utterance.lang = 'en-US';

      window.speechSynthesis.speak(utterance);
    } else {
      alert("Text-to-speech not supported in this browser.");
    }
  };

  return (
    <button
      onClick={speak}
      className="p-2 bg-blue-100 text-blue-600 rounded-full hover:bg-blue-200 transition-colors"
      title="Read Aloud"
    >
      <Volume2 size={20} />
    </button>
  );
};

export default VoiceAssistant;
