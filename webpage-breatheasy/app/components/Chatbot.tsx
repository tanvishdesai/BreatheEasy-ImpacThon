import React, { useState } from 'react';
import { MessageSquare, X, Send } from 'lucide-react';
import { translations } from '../locales';

interface ChatbotProps {
  stats: { avg: number; max: number };
  lang?: string;
}

const Chatbot: React.FC<ChatbotProps> = ({ stats, lang = 'en' }) => {
  const [isOpen, setIsOpen] = useState(false);
  const [messages, setMessages] = useState<{role: 'user' | 'bot', text: string}[]>([
    { role: 'bot', text: "Hi! I'm BreatheEasy Bot. Ask me about the air quality!" }
  ]);
  const [input, setInput] = useState('');
  const t = translations[lang as keyof typeof translations] || translations['en'];

  const handleSend = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;

    const userMsg = input;
    setMessages(prev => [...prev, { role: 'user', text: userMsg }]);
    setInput('');

    // Simulate response
    setTimeout(() => {
        let botMsg = "I'm not sure about that.";
        const lowerInput = userMsg.toLowerCase();

        if (lowerInput.includes('run') || lowerInput.includes('jog') || lowerInput.includes('exercise')) {
            if (stats.avg > 50) {
                botMsg = `I wouldn't recommend it. PM2.5 is ${stats.avg.toFixed(1)} in your area, which is unhealthy.`;
            } else {
                botMsg = "Yes, it's safe to go for a run today!";
            }
        } else if (lowerInput.includes('safe') || lowerInput.includes('quality')) {
             if (stats.avg > 50) {
                botMsg = `The air quality is poor (Average PM2.5: ${stats.avg.toFixed(1)}). Wear a mask if you go outside.`;
             } else {
                botMsg = `The air quality is good (Average PM2.5: ${stats.avg.toFixed(1)}). Enjoy the fresh air!`;
             }
        } else if (lowerInput.includes('hello') || lowerInput.includes('hi')) {
            botMsg = "Hello! How can I help you stay healthy today?";
        }

        setMessages(prev => [...prev, { role: 'bot', text: botMsg }]);
    }, 1000);
  };

  return (
    <>
      {/* Floating Button */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="fixed bottom-6 right-6 bg-blue-600 text-white p-4 rounded-full shadow-lg hover:bg-blue-700 transition-colors z-[2000]"
      >
        {isOpen ? <X size={24} /> : <MessageSquare size={24} />}
      </button>

      {/* Chat Window */}
      {isOpen && (
        <div className="fixed bottom-24 right-6 w-80 bg-white rounded-lg shadow-xl border border-gray-200 z-[2000] flex flex-col overflow-hidden">
          <div className="bg-blue-600 text-white p-4 font-bold flex justify-between items-center">
            <span>BreatheEasy Bot</span>
          </div>

          <div className="h-64 overflow-y-auto p-4 bg-gray-50 flex flex-col gap-3">
            {messages.map((msg, idx) => (
              <div key={idx} className={`max-w-[80%] p-3 rounded-lg text-sm ${msg.role === 'user' ? 'bg-blue-100 self-end text-blue-900' : 'bg-white border self-start text-gray-800'}`}>
                {msg.text}
              </div>
            ))}
          </div>

          <form onSubmit={handleSend} className="p-3 border-t bg-white flex gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask me something..."
              className="flex-1 border rounded px-2 py-1 text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 text-black"
            />
            <button type="submit" className="bg-blue-600 text-white p-2 rounded hover:bg-blue-700">
              <Send size={16} />
            </button>
          </form>
        </div>
      )}
    </>
  );
};

export default Chatbot;
