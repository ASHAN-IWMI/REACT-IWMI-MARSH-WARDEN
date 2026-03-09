import { useState, useRef, useEffect } from 'react';
import Login from './Login';
import { loadUser, exchangeCodeForToken, getUserInfo, saveUser, logoutUser } from './auth';
import kokkuImage from '../kokku.png';

const API_URL = import.meta.env.VITE_API_URL || '';

// ─────────────────────────────────────────────────────────────────────────────
// Resilient fetch with exponential back-off
// ─────────────────────────────────────────────────────────────────────────────
const fetchWithRetry = async (url, options = {}, retries = 3, backoff = 1000) => {
  try {
    const res = await fetch(url, options);
    if (!res.ok && retries > 0) {
      await new Promise(r => setTimeout(r, backoff));
      return fetchWithRetry(url, options, retries - 1, backoff * 2);
    }
    return res;
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    if (retries > 0) {
      await new Promise(r => setTimeout(r, backoff));
      return fetchWithRetry(url, options, retries - 1, backoff * 2);
    }
    throw err;
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// Markdown renderer (reused from original App.js)
// ─────────────────────────────────────────────────────────────────────────────
const formatInlineStyles = (text) => {
  const parts = [];
  let lastIndex = 0;
  const boldRegex = /(\*\*|__)(.*?)\1/g;
  let match;
  while ((match = boldRegex.exec(text)) !== null) {
    if (match.index > lastIndex) parts.push(text.substring(lastIndex, match.index));
    parts.push(<strong key={match.index}>{match[2]}</strong>);
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) parts.push(text.substring(lastIndex));
  return parts.length > 0 ? parts : text;
};

const renderLine = (line, key, isDark) => {
  const t = line.trim();
  const textColor = isDark ? '#e5e7eb' : '#374151';
  const headColor = isDark ? '#f3f4f6' : '#111827';

  if (t.startsWith('• ') || t.startsWith('- ') || t.startsWith('* ')) {
    const content = t.substring(2).trim();
    return (
      <div key={key} style={{ display:'flex', marginBottom:'6px', alignItems:'flex-start', color:textColor }}>
        <span style={{ marginRight:'8px', fontWeight:'900', flexShrink:0, fontSize:'18px', color:headColor }}>•</span>
        <span style={{ flex:1 }}>{formatInlineStyles(content)}</span>
      </div>
    );
  }
  if (/^\d+\./.test(t)) {
    const m = t.match(/^(\d+\.)\s*(.+)$/);
    if (m) return (
      <div key={key} style={{ display:'flex', marginBottom:'8px', marginLeft:'16px', alignItems:'flex-start', color:textColor }}>
        <span style={{ marginRight:'8px', fontWeight:'500', flexShrink:0 }}>{m[1]}</span>
        <span style={{ flex:1 }}>{formatInlineStyles(m[2])}</span>
      </div>
    );
  }
  if (t.startsWith('###')) return <h4 key={key} style={{ fontSize:'17px', fontWeight:'600', margin:'12px 0 8px', color:headColor }}>{t.substring(3).trim()}</h4>;
  if (t.startsWith('##'))  return <h3 key={key} style={{ fontSize:'18px', fontWeight:'600', margin:'16px 0 8px', color:headColor }}>{t.substring(2).trim()}</h3>;
  if (t.startsWith('#'))   return <h2 key={key} style={{ fontSize:'21px', fontWeight:'700', margin:'18px 0 12px', color:headColor }}>{t.substring(1).trim()}</h2>;
  return <p key={key} style={{ marginBottom:'10px', lineHeight:'1.5', color:textColor }}>{formatInlineStyles(t)}</p>;
};

const isMarkdownTableSeparator = (line) => {
  const t = line.trim();
  return /\|/.test(t) && /^[:|\-\s]+$/.test(t.replace(/\|/g, ''));
};

const parseTableRow = (line) => line
  .trim()
  .replace(/^\|/, '')
  .replace(/\|$/, '')
  .split('|')
  .map(cell => cell.trim());

const renderFormattedText = (text, isDark = false) => {
  const lines = text.split('\n');
  const elements = [];
  let idx = 0;

  while (idx < lines.length) {
    const line = lines[idx];
    const nextLine = lines[idx + 1];

    if (line.trim() && nextLine && line.includes('|') && isMarkdownTableSeparator(nextLine)) {
      const header = parseTableRow(line);
      const rows = [];
      idx += 2;

      while (idx < lines.length && lines[idx].trim() && lines[idx].includes('|')) {
        rows.push(parseTableRow(lines[idx]));
        idx += 1;
      }

      elements.push(
        <div key={`table-${idx}`} style={{ width:'100%', overflowX:'auto', margin:'12px 0 16px' }}>
          <table style={{
            width:'100%',
            borderCollapse:'collapse',
            minWidth:'420px',
            backgroundColor: isDark ? '#0f172a' : '#ffffff',
            border:`1px solid ${isDark ? '#334155' : '#cbd5e1'}`,
            borderRadius:'10px',
            overflow:'hidden',
          }}>
            <thead>
              <tr>
                {header.map((cell, cellIdx) => (
                  <th key={cellIdx} style={{
                    textAlign:'left',
                    padding:'10px 12px',
                    fontSize:'13px',
                    fontWeight:'700',
                    color: isDark ? '#f8fafc' : '#0f172a',
                    backgroundColor: isDark ? '#1e293b' : '#e2e8f0',
                    borderBottom:`1px solid ${isDark ? '#334155' : '#cbd5e1'}`,
                  }}>
                    {formatInlineStyles(cell)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rowIdx) => (
                <tr key={rowIdx}>
                  {header.map((_, cellIdx) => (
                    <td key={cellIdx} style={{
                      padding:'10px 12px',
                      fontSize:'13px',
                      lineHeight:'1.5',
                      color: isDark ? '#e5e7eb' : '#334155',
                      backgroundColor: rowIdx % 2 === 0
                        ? (isDark ? '#111827' : '#f8fafc')
                        : (isDark ? '#0f172a' : '#ffffff'),
                      borderBottom:`1px solid ${isDark ? '#1e293b' : '#e2e8f0'}`,
                      verticalAlign:'top',
                    }}>
                      {formatInlineStyles(row[cellIdx] || '')}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    if (line.trim()) {
      elements.push(renderLine(line, idx, isDark));
    } else if (idx > 0 && lines[idx - 1].trim()) {
      elements.push(<div key={idx} style={{ height:'8px' }} />);
    }
    idx += 1;
  }

  return elements;
};

// ─────────────────────────────────────────────────────────────────────────────
// Brand colours
// ─────────────────────────────────────────────────────────────────────────────
const C = {
  primary:  '#1a759f',
  deepBlue: '#184e77',
  darkBg:   '#0a2342',
  lightBg:  '#f0f9ff',
  uiGreen:  '#3fa57f',
  uiGreenDark: '#2f8f6d',
};

// ─────────────────────────────────────────────────────────────────────────────
// App
// ─────────────────────────────────────────────────────────────────────────────
export default function App() {
  const [user,             setUser]             = useState(null);
  const [messages,         setMessages]         = useState([]);
  const [inputText,        setInputText]        = useState('');
  const [isLoading,        setIsLoading]        = useState(false);
  const isLoadingRef                            = useRef(false);
  const [darkMode,         setDarkMode]         = useState(true);
  const [sidebarOpen,      setSidebarOpen]      = useState(true);
  const [sessions,         setSessions]         = useState([]);
  const [currentSessionId, setCurrentSessionId] = useState(`session-${Date.now()}`);
  const [connectionStatus, setConnectionStatus] = useState('checking');
  const [selectedModel,    setSelectedModel]    = useState('gemma-3-4b-it');
  const [availableModels,  setAvailableModels]  = useState([]);
  const [showSrcPanel,     setShowSrcPanel]     = useState(false);
  const [currentSources,   setCurrentSources]   = useState([]);
  const [searchMode,       setSearchMode]       = useState('fast');
  const messagesEndRef                          = useRef(null);
  const inputRef                                = useRef(null);
  const streamRenderRef                         = useRef({ messageId: null, pending: '', fullText: '', timer: null });

  // ── Auth callback handling ───────────────────────────────────────────────
  useEffect(() => {
    const initAuth = async () => {
      const params = new URLSearchParams(window.location.search);
      const code   = params.get('code');
      if (code) {
        window.history.replaceState({}, document.title, window.location.pathname);
        try {
          setIsLoading(true);
          const tokenData = await exchangeCodeForToken(code);
          const userData  = await getUserInfo(tokenData.access_token);
          const full      = { ...userData, ...tokenData };
          saveUser(full);
          setUser(full);
        } catch (e) { console.error('Auth error:', e); }
        finally     { setIsLoading(false); }
      } else {
        const stored = loadUser();
        if (stored) setUser(stored);
      }
    };
    initAuth();
  }, []);

  useEffect(() => { if (user) initApp(); }, [user]);

  useEffect(() => { messagesEndRef.current?.scrollIntoView({ behavior:'smooth' }); }, [messages]);
  useEffect(() => () => {
    if (streamRenderRef.current.timer) clearTimeout(streamRenderRef.current.timer);
  }, []);

  const updateStreamingMessage = (messageId, text, isStreaming = true) => {
    setMessages(prev => prev.map(m =>
      m.id === messageId ? { ...m, text, isThinking: false, isStreaming } : m
    ));
  };

  const stopRealtimeRenderer = () => {
    if (streamRenderRef.current.timer) {
      clearTimeout(streamRenderRef.current.timer);
    }
    streamRenderRef.current.timer = null;
  };

  const flushRealtimeRenderer = (messageId, finalText = null, isStreaming = false) => {
    if (streamRenderRef.current.messageId !== messageId) return;
    stopRealtimeRenderer();
    if (typeof finalText === 'string') {
      streamRenderRef.current.fullText = finalText;
      streamRenderRef.current.pending = '';
    } else if (streamRenderRef.current.pending) {
      streamRenderRef.current.fullText += streamRenderRef.current.pending;
      streamRenderRef.current.pending = '';
    }
    updateStreamingMessage(messageId, streamRenderRef.current.fullText, isStreaming);
  };

  const startRealtimeRenderer = (messageId) => {
    if (streamRenderRef.current.timer || streamRenderRef.current.messageId !== messageId) return;

    const paintNext = () => {
      if (streamRenderRef.current.messageId !== messageId) {
        stopRealtimeRenderer();
        return;
      }

      if (!streamRenderRef.current.pending) {
        streamRenderRef.current.timer = null;
        return;
      }

      const nextChunkSize = streamRenderRef.current.pending.startsWith('\n') ? 1 : Math.min(14, streamRenderRef.current.pending.length);
      const nextChunk = streamRenderRef.current.pending.slice(0, nextChunkSize);
      streamRenderRef.current.pending = streamRenderRef.current.pending.slice(nextChunkSize);
      streamRenderRef.current.fullText += nextChunk;
      updateStreamingMessage(messageId, streamRenderRef.current.fullText, true);

      const delay = /[.!?\n:]$/.test(nextChunk) ? 24 : 12;
      streamRenderRef.current.timer = setTimeout(paintNext, delay);
    };

    streamRenderRef.current.timer = setTimeout(paintNext, 0);
  };

  const queueRealtimeChunk = (messageId, chunk) => {
    if (!chunk) return;
    if (streamRenderRef.current.messageId !== messageId) {
      stopRealtimeRenderer();
      streamRenderRef.current.messageId = messageId;
      streamRenderRef.current.pending = '';
      streamRenderRef.current.fullText = '';
    }
    streamRenderRef.current.pending += chunk;
    startRealtimeRenderer(messageId);
  };

  // ── App init ─────────────────────────────────────────────────────────────
  const initApp = async () => {
    await checkConnection();
    await fetchModels();
    await loadSessions();
    await loadSession(currentSessionId);
  };

  const checkConnection = async () => {
    try {
      const r = await fetch(`${API_URL}/api/health`);
      const d = await r.json();
      setConnectionStatus(d.status === 'healthy' ? 'connected' : 'error');
    } catch {
      setConnectionStatus('disconnected');
    }
  };

  const fetchModels = async () => {
    try {
      const r = await fetch(`${API_URL}/api/models`);
      const d = await r.json();
      if (d.available_models) {
        setAvailableModels(d.available_models);
        if (d.current_model) setSelectedModel(d.current_model);
      }
    } catch { /* silent */ }
  };

  const loadSessions = async () => {
    try {
      const r = await fetch(`${API_URL}/api/sessions`);
      const d = await r.json();
      if (d.sessions) setSessions(d.sessions);
    } catch { /* silent */ }
  };

  const loadSession = async (sid) => {
    try {
      const r = await fetch(`${API_URL}/api/session/${sid}`);
      const d = await r.json();
      if (d.messages) {
        setMessages(d.messages.map(m => ({
          id: m.id, text: m.content, isUser: m.role === 'user',
          sources: m.sources || [], timestamp: m.timestamp, mode: m.mode,
        })));
        setCurrentSessionId(sid);
      }
    } catch {
      if (messages.length === 0) setMessages([welcomeMsg()]);
    }
  };

  const welcomeMsg = () => ({
    id: 1,
    text: "Welcome to Marsh Warden! 🌊 I'm your AI-powered assistant for wetland conservation and environmental policy analysis in Sri Lanka. Ask me anything about conservation strategies, regulatory frameworks, ecosystem services, or climate adaptation.",
    isUser: false,
  });

  // ── New chat ─────────────────────────────────────────────────────────────
  const handleNewChat = async () => {
    try {
      await fetch(`${API_URL}/api/clear-history`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: currentSessionId }),
      });
    } catch { /* silent */ }
    const newId = `session-${Date.now()}`;
    setCurrentSessionId(newId);
    setMessages([welcomeMsg()]);
    await loadSessions();
  };

  // ── Send message (SSE streaming) ─────────────────────────────────────────
  const handleSendMessage = async () => {
    if (!inputText.trim() || isLoading) return;
    const userCount = messages.filter(m => m.isUser).length;
    if (userCount >= 15) return;

    const mode        = searchMode;
    const userMessage = { id: Date.now(), text: inputText, isUser: true, mode };
    setMessages(prev => [...prev, userMessage]);
    const currentInput = inputText;
    setInputText('');
    isLoadingRef.current = true;
    setIsLoading(true);

    const aiId = Date.now() + 1;
    setMessages(prev => [...prev, {
      id: aiId, text: '', isUser: false, sources: [], isThinking: true, isStreaming: false, mode,
      thinkingText: mode === 'fast' ? '⚡ Searching…' : '🧠 Deep research in progress…',
    }]);

    const controller      = new AbortController();
    const inactivityMs    = mode === 'fast' ? 60_000 : 300_000;
    let   inactivityTimer = null;
    const resetTimer      = () => {
      clearTimeout(inactivityTimer);
      inactivityTimer = setTimeout(() => {
        if (isLoadingRef.current) controller.abort();
      }, inactivityMs);
    };
    resetTimer();

    try {
      const res = await fetchWithRetry(`${API_URL}/api/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: currentInput, session_id: currentSessionId, mode }),
        signal: controller.signal,
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      streamRenderRef.current.messageId = aiId;
      streamRenderRef.current.pending = '';
      streamRenderRef.current.fullText = '';
      let fullText = '';
      let sseBuffer = '';

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let   isDone  = false;

      while (!isDone) {
        const { done, value } = await reader.read();
        if (done) break;
        resetTimer();
        sseBuffer += decoder.decode(value, { stream: true });
        sseBuffer  = sseBuffer.replace(/\r\n/g, '\n');
        const events = sseBuffer.split('\n\n');
        sseBuffer    = events.pop() ?? '';

        for (const event of events) {
          const dataLines = event.split('\n').filter(l => l.startsWith('data:'));
          if (!dataLines.length) continue;
          const dataStr = dataLines.map(l => l.slice(5).trimStart()).join('\n').trim();

          if (dataStr === '[DONE]') {
            isDone = true;
            try { await reader.cancel(); } catch { /* ok */ }
            break;
          }
          if (!dataStr) continue;

          try {
            const data = JSON.parse(dataStr);
            if (data.type === 'answer') {
              fullText += data.content;
              queueRealtimeChunk(aiId, data.content);
            } else if (data.type === 'sources') {
              setMessages(prev => prev.map(m =>
                m.id === aiId ? { ...m, sources: data.content } : m
              ));
            } else if (data.type === 'observation') {
              setMessages(prev => prev.map(m =>
                m.id === aiId ? { ...m, isThinking: true, thinkingText: '🔍 Reviewing sources…' } : m
              ));
            } else if (data.type === 'error') {
              setMessages(prev => prev.map(m =>
                m.id === aiId ? { ...m, text: `❌ ${data.content}`, isThinking: false, isStreaming: false } : m
              ));
              isDone = true;
            } else if (data.type === 'session_id') {
              setCurrentSessionId(data.content);
            }
          } catch (e) {
            // plain text fallback
            fullText += dataStr;
            queueRealtimeChunk(aiId, dataStr);
          }
        }
      }

      flushRealtimeRenderer(aiId, fullText, false);
      await loadSessions();
    } catch (err) {
      const isAbort = err?.name === 'AbortError';
      stopRealtimeRenderer();
      setMessages(prev => prev.map(m =>
        m.id === aiId ? {
          ...m,
          text: isAbort
            ? '⚠️ The request took too long. Retrying or asking a shorter question may help.'
            : `❌ Network error: ${err.message}`,
          isThinking: false,
          isStreaming: false,
        } : m
      ));
      if (!isAbort) { setConnectionStatus('disconnected'); setTimeout(checkConnection, 2000); }
    } finally {
      clearTimeout(inactivityTimer);
      isLoadingRef.current = false;
      setIsLoading(false);
      if (streamRenderRef.current.messageId === aiId) {
        flushRealtimeRenderer(aiId, null, false);
        streamRenderRef.current.messageId = null;
      }
      setMessages(prev => prev.map(m => m.id === aiId ? { ...m, isThinking: false, isStreaming: false } : m));
      setTimeout(() => { inputRef.current?.focus(); }, 300);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSendMessage(); }
  };

  const userCount = messages.filter(m => m.isUser).length;

  // ─────────────────────────────────────────────────────────────────────────
  // RENDER – Login gate
  // ─────────────────────────────────────────────────────────────────────────
  if (!user) return (
    <div style={{
      display:'flex', alignItems:'center', justifyContent:'center',
      height:'100vh', width:'100vw',
      backgroundColor: darkMode ? C.darkBg : C.lightBg,
    }}>
      <div style={{
        backgroundColor: darkMode ? '#111827' : '#fff', padding:'40px', borderRadius:'16px',
        boxShadow:'0 10px 25px rgba(0,0,0,0.2)', textAlign:'center', maxWidth:'400px', width:'90%',
        border:`1px solid ${darkMode ? '#374151' : '#e5e7eb'}`,
      }}>
        <div style={{ fontSize:'48px', marginBottom:'20px' }}>🌿</div>
        <h1 style={{ fontSize:'24px', fontWeight:'700', marginBottom:'8px', color: darkMode ? '#fff' : '#111827' }}>
          Marsh Warden
        </h1>
        <p style={{ color: darkMode ? '#9ca3af' : '#6b7280', marginBottom:'32px' }}>
          Wetland Conservation &amp; Policy Research Portal — Sri Lanka
        </p>
        <Login onLogin={setUser} />
      </div>
    </div>
  );

  // ─────────────────────────────────────────────────────────────────────────
  // RENDER – Main App
  // ─────────────────────────────────────────────────────────────────────────
  return (
    <div style={{
      display:'flex', height:'100vh', width:'100vw', overflow:'hidden',
      fontFamily:'-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
      backgroundColor: darkMode ? '#0f172a' : '#f8fafc',
      color: darkMode ? '#f1f5f9' : '#1e293b',
    }}>
      {/* ── Connection banner ─────────────────────────────────────────── */}
      {connectionStatus !== 'connected' && (
        <div style={{
          position:'fixed', top:0, left:0, right:0, padding:'8px',
          backgroundColor: connectionStatus === 'checking' ? '#f59e0b' : '#ef4444',
          color:'#fff', textAlign:'center', fontSize:'14px', fontWeight:'500', zIndex:1000,
        }}>
          {connectionStatus === 'checking'
            ? '🔄 Connecting to research backend…'
            : `❌ Backend disconnected – ensure Flask is running on ${API_URL}`}
        </div>
      )}

      {/* ── Sources side-panel ────────────────────────────────────────── */}
      {showSrcPanel && (
        <div style={{
          position:'fixed', right:0, top:0, bottom:0, width:'400px', zIndex:999,
          backgroundColor: darkMode ? '#111827' : '#fff',
          borderLeft:`1px solid ${darkMode ? '#374151' : '#e5e7eb'}`,
          display:'flex', flexDirection:'column',
        }}>
          <div style={{ padding:'16px', borderBottom:`1px solid ${darkMode ? '#374151' : '#e5e7eb'}`, display:'flex', justifyContent:'space-between', alignItems:'center' }}>
            <h3 style={{ margin:0, fontSize:'16px', fontWeight:'600' }}>📚 Research Sources</h3>
            <button onClick={() => setShowSrcPanel(false)} style={{ background:'none', border:'none', cursor:'pointer', fontSize:'20px', color: darkMode ? '#9ca3af' : '#6b7280' }}>×</button>
          </div>
          <div style={{ flex:1, overflow:'auto', padding:'16px' }}>
            {currentSources.map((src, i) => (
              <div key={i} style={{
                marginBottom:'16px', padding:'12px', borderRadius:'8px',
                backgroundColor: darkMode ? '#1f2937' : '#f9fafb',
                border:`1px solid ${darkMode ? '#374151' : '#e5e7eb'}`,
              }}>
                <div style={{ display:'flex', justifyContent:'space-between', marginBottom:'8px' }}>
                  <span style={{ fontWeight:'600', fontSize:'14px', color: darkMode ? '#f3f4f6' : '#111827' }}>
                    #{src.rank} {src.filename}
                  </span>
                  <span style={{ padding:'2px 8px', backgroundColor: darkMode ? '#374151' : '#e5e7eb', borderRadius:'4px', fontSize:'12px', color: darkMode ? '#d1d5db' : '#6b7280' }}>
                    p.{src.page} | {src.relevance_score?.toFixed(3)}
                  </span>
                </div>
                <div style={{ fontSize:'13px', color: darkMode ? '#d1d5db' : '#4b5563', lineHeight:'1.5', fontStyle:'italic' }}>
                  "{src.content}…"
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Sidebar toggle ────────────────────────────────────────────── */}
      <div onClick={() => setSidebarOpen(!sidebarOpen)} style={{
        position:'absolute', top:'8px', left: sidebarOpen ? '290px' : '16px',
        zIndex:50, background:'transparent', border:'none', padding:'8px',
        cursor:'pointer', transition:'left 0.3s ease', userSelect:'none',
        color: darkMode ? '#fff' : '#000',
        marginTop: connectionStatus !== 'connected' ? '32px' : 0,
      }}>
        {sidebarOpen
          ? <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><polyline points="11 17 6 12 11 7"/><polyline points="18 17 13 12 18 7"/></svg>
          : <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><polyline points="13 17 18 12 13 7"/><polyline points="6 17 11 12 6 7"/></svg>
        }
      </div>

      {/* ── Sidebar ───────────────────────────────────────────────────── */}
      {sidebarOpen && (
        <div style={{
          width:'300px', backgroundColor: darkMode ? '#1e293b' : '#f0fdf4',
          borderRight:`1px solid ${darkMode ? '#334155' : '#e2e8f0'}`,
          padding:'24px 16px', display:'flex', flexDirection:'column', gap:'16px',
          overflowY:'auto', flexShrink:0,
          marginTop: connectionStatus !== 'connected' ? '32px' : 0,
        }}>
          {/* Profile */}
          <div style={{
            background:`linear-gradient(145deg, ${C.uiGreen}, ${C.uiGreenDark})`,
            borderRadius:'16px', padding:'20px 16px',
            display:'flex', flexDirection:'column', alignItems:'center', color:'#fff',
          }}>
            <img
              src={user?.picture || 'https://cdn-icons-png.flaticon.com/512/149/149071.png'}
              alt="avatar" style={{ width:'56px', height:'56px', borderRadius:'50%', objectFit:'cover', marginBottom:'10px' }}
            />
            <div style={{ fontWeight:'bold', fontSize:'14px' }}>{user?.name || 'Guest'}</div>
            <div style={{ fontSize:'11px', opacity:0.9 }}>{user?.email || ''}</div>
          </div>

          {/* Buttons */}
          {[
            ['↗️ Sign Out',    C.uiGreen, () => { logoutUser(); setUser(null); }],
            [darkMode ? '☀️ Light Mode' : '🌙 Dark Mode', C.uiGreen, () => setDarkMode(!darkMode)],
          ].map(([label, bg, fn]) => (
            <button key={label} onClick={fn} style={{
              width:'100%', padding:'10px 16px', borderRadius:'20px', border:'none',
              backgroundColor:bg, color:'#fff', fontWeight:'600', fontSize:'14px', cursor:'pointer',
            }}>{label}</button>
          ))}

          {/* Mode selector */}
          <div>
            <div style={{ fontSize:'12px', fontWeight:'700', color:'#4b5563', marginBottom:'8px', letterSpacing:'0.05em' }}>SEARCH MODE</div>
            <div style={{ display:'flex', gap:'8px' }}>
              {['fast','thinking'].map(m => (
                <button key={m} onClick={() => setSearchMode(m)} style={{
                  flex:1, padding:'8px', borderRadius:'12px', border:'none', cursor:'pointer',
                  backgroundColor: searchMode === m ? C.uiGreenDark : C.uiGreen,
                  color:'#fff',
                  fontWeight:'600', fontSize:'13px',
                }}>
                  {m === 'fast' ? '⚡ Fast' : '🧠 Think'}
                </button>
              ))}
            </div>
          </div>

          {/* Chat management */}
          <div>
            <div style={{ fontSize:'12px', fontWeight:'700', color:'#4b5563', marginBottom:'8px', letterSpacing:'0.05em' }}>CHAT MANAGEMENT</div>
            <div style={{ display:'flex', gap:'8px' }}>
              {[['✨ New',C.uiGreen,handleNewChat],['🗑️ Clear',C.uiGreen,() => setMessages([])]].map(([l,c,fn]) => (
                <button key={l} onClick={fn} style={{
                  flex:1, padding:'10px', borderRadius:'20px', border:'none',
                  backgroundColor:c, color:'#fff', fontWeight:'600', fontSize:'13px', cursor:'pointer',
                }}>{l}</button>
              ))}
            </div>
          </div>

          {/* Session list */}
          {sessions.length > 0 && (
            <div>
              <div style={{ fontSize:'12px', fontWeight:'700', color:'#4b5563', marginBottom:'8px', letterSpacing:'0.05em' }}>CONVERSATIONS</div>
              {sessions.slice(0, 6).map(s => (
                <div key={s.session_id} onClick={() => loadSession(s.session_id)} style={{
                  padding:'8px', fontSize:'13px', cursor:'pointer', borderRadius:'8px', marginBottom:'4px',
                  color: s.session_id === currentSessionId ? '#fff' : (darkMode ? '#94a3b8' : '#4b5563'),
                  fontWeight: s.session_id === currentSessionId ? '600' : '400',
                  backgroundColor: s.session_id === currentSessionId ? C.uiGreen : 'transparent',
                  whiteSpace:'nowrap', overflow:'hidden', textOverflow:'ellipsis',
                }}>
                  💬 {s.title}
                </div>
              ))}
            </div>
          )}

          <details style={{
            marginTop:'auto',
            borderRadius:'14px',
            overflow:'hidden',
            border:`1px solid ${darkMode ? '#334155' : '#cbd5e1'}`,
            backgroundColor: darkMode ? '#0f172a' : '#ffffff',
            boxShadow: darkMode ? 'none' : '0 8px 20px rgba(15,23,42,0.06)',
          }}>
            <summary style={{
              listStyle:'none',
              cursor:'pointer',
              padding:'14px 16px',
              fontSize:'12px',
              fontWeight:'700',
              letterSpacing:'0.05em',
              color: darkMode ? '#cbd5e1' : '#334155',
              background:`linear-gradient(135deg, ${darkMode ? '#10243f' : '#ecfeff'}, ${darkMode ? '#16324f' : '#f0fdf4'})`,
            }}>
              DOCUMENTATION
            </summary>
            <div style={{ padding:'14px 16px', display:'grid', gap:'12px' }}>
              <div style={{
                padding:'12px',
                borderRadius:'12px',
                backgroundColor: darkMode ? '#111827' : '#f8fafc',
                border:`1px solid ${darkMode ? '#1f2937' : '#e2e8f0'}`,
              }}>
                <div style={{ fontSize:'13px', fontWeight:'700', color: darkMode ? '#f8fafc' : '#0f172a', marginBottom:'6px' }}>
                  Marsh Fast
                </div>
                <div style={{ fontSize:'12px', lineHeight:'1.55', color: darkMode ? '#cbd5e1' : '#475569' }}>
                  Best for direct questions, short factual lookups, and quick document-grounded answers. It uses fast retrieval and verification to return a concise response with sources.
                </div>
              </div>

              <div style={{
                padding:'12px',
                borderRadius:'12px',
                backgroundColor: darkMode ? '#111827' : '#f8fafc',
                border:`1px solid ${darkMode ? '#1f2937' : '#e2e8f0'}`,
              }}>
                <div style={{ fontSize:'13px', fontWeight:'700', color: darkMode ? '#f8fafc' : '#0f172a', marginBottom:'6px' }}>
                  Marsh Thinking
                </div>
                <div style={{ fontSize:'12px', lineHeight:'1.55', color: darkMode ? '#cbd5e1' : '#475569' }}>
                  Best for descriptive, explanatory, and multi-part research questions. It spends more time comparing evidence, checking sources, and building a fuller answer.
                </div>
              </div>
            </div>
          </details>
        </div>
      )}

      {/* ── Main chat area ────────────────────────────────────────────── */}
      <div style={{
        flex:1, display:'flex', flexDirection:'column', overflowY:'auto', overflowX:'hidden', minWidth:0,
        marginTop: connectionStatus !== 'connected' ? '32px' : 0,
      }}>
        {/* Header banner */}
        <header style={{
          background:'transparent',
          position:'relative', height:'360px', display:'flex', flexDirection:'column',
          alignItems:'center', justifyContent:'flex-start', paddingTop:0,
          color:'#fff', flexShrink:0, overflow:'hidden',
          transition:'transform 0.28s ease, box-shadow 0.28s ease, filter 0.28s ease',
          boxShadow:'0 18px 36px rgba(47,143,109,0.22)',
        }}>
          <div style={{
            position:'absolute', top:0, left:0, right:0, height:'110px', zIndex:9,
            display:'flex', flexDirection:'column', alignItems:'center', justifyContent:'center',
            background:`linear-gradient(to right, ${C.uiGreen}, ${C.uiGreenDark})`,
          }} />
          <div style={{
            position:'absolute', top:'20px', right:'20px',
            backgroundColor:C.uiGreen, backdropFilter:'blur(4px)',
            padding:'6px 12px', borderRadius:'20px', fontSize:'12px', fontWeight:'600', zIndex:2,
            boxShadow:'0 8px 20px rgba(63,165,127,0.28)',
            transition:'transform 0.28s ease, box-shadow 0.28s ease, opacity 0.28s ease',
          }}>
            🌍 Powered by IWMI Research
          </div>
          <div style={{
            position:'relative', zIndex:10, height:'110px',
            display:'flex', flexDirection:'column', alignItems:'center', justifyContent:'center',
            padding:'20px 20px 12px',
          }}>
            <h1 style={{ fontSize:'30px', fontWeight:'800', margin:'0 0 6px', transition:'transform 0.32s ease, letter-spacing 0.32s ease, opacity 0.32s ease' }}>Marsh Warden</h1>
            <p style={{ fontSize:'13px', opacity:0.9, margin:0, textAlign:'center', transition:'transform 0.32s ease, opacity 0.32s ease' }}>
              Wetland Information &amp; Conservation Policy Assistant — Sri Lanka
            </p>
          </div>
          <div style={{
            position:'absolute', left:0, right:0, bottom:0, top:'110px',
            display:'flex', alignItems:'flex-end', justifyContent:'center',
            overflow:'hidden',
          }}>
            <img
              src={kokkuImage}
              alt="Wetland birds"
              style={{
                width:'100%',
                height:'auto',
                display:'block',
                opacity:1,
                imageRendering:'auto',
              }}
            />
            <div style={{
              position:'absolute',
              inset:0,
              background:'linear-gradient(to bottom, rgba(63,165,127,0.02), rgba(255,255,255,0.04))',
            }} />
          </div>
          <div style={{
            position:'absolute', bottom:0, left:0, width:'100%', height:'80px',
            background:'linear-gradient(to bottom, transparent, rgba(63,165,127,0.3))',
          }} />
        </header>

        {/* Messages */}
        <div style={{
          padding:'24px 32px',
          display:'flex', flexDirection:'column', alignItems:'center',
          backgroundColor: darkMode ? '#111827' : '#f8fafc',
        }}>
          {/* Message limit warning */}
          {userCount >= 12 && (
            <div style={{
              width:'100%', maxWidth:'800px', backgroundColor:'#fffbeb',
              border:'1px solid #f59e0b', borderRadius:'8px', padding:'12px 16px',
              marginBottom:'16px', color:'#92400e', fontWeight:'500', textAlign:'center',
            }}>
              {userCount >= 15
                ? '⚠️ You have reached the 15-question limit for this session.'
                : `💡 ${userCount}/15 questions used. Consider starting a new chat soon.`}
              <button onClick={handleNewChat} style={{
                marginLeft:'12px', padding:'4px 12px', backgroundColor:'#92400e',
                color:'#fff', border:'none', borderRadius:'20px', cursor:'pointer',
                fontSize:'12px', fontWeight:'600',
              }}>New Chat</button>
            </div>
          )}

          {/* Welcome card */}
          {messages.length === 0 && (
            <div style={{
              backgroundColor: darkMode ? '#0c4a6e' : '#e0f2fe',
              borderRadius:'12px', padding:'24px', width:'100%', maxWidth:'800px',
              borderLeft:'4px solid #38bdf8', marginTop:'16px',
              color: darkMode ? '#f1f5f9' : '#1e293b',
            }}>
              <h3 style={{ margin:'0 0 12px', fontSize:'17px', fontWeight:'700' }}>
                🌿 Welcome to Marsh Warden
              </h3>
              <p style={{ margin:'0 0 12px', fontSize:'14px' }}>
                I'm your AI-powered expert for Sri Lankan wetland conservation. Ask me about:
              </p>
              <ul style={{ listStyle:'none', padding:0, margin:0 }}>
                {['Wetland conservation strategies & restoration techniques',
                  'Environmental policy frameworks & regulatory compliance',
                  'Nature-based solutions & ecosystem services',
                  'Climate adaptation through wetland management',
                  'Biodiversity conservation policies & legislation',
                ].map(item => (
                  <li key={item} style={{ display:'flex', gap:'8px', marginBottom:'6px', fontSize:'13px' }}>
                    <span style={{ color:'#38bdf8', fontWeight:'bold' }}>•</span> {item}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Message bubbles */}
          {messages.map(msg => (
            <div key={msg.id} style={{
              width:'100%', maxWidth:'800px', display:'flex', gap:'12px',
              alignItems:'flex-start', marginTop:'16px',
              justifyContent: msg.isUser ? 'flex-end' : 'flex-start',
            }}>
              {!msg.isUser && (
                <div style={{
                  width:'36px', height:'36px', minWidth:'36px', borderRadius:'50%',
                  backgroundColor: C.primary, display:'flex', alignItems:'center',
                  justifyContent:'center', color:'#fff', fontSize:'16px', flexShrink:0,
                }}>🌿</div>
              )}
              <div style={{ flex: msg.isUser ? '0 1 auto' : 1, minWidth:'100px', width: msg.isUser ? 'auto' : '100%' }}>
                <div style={{
                  padding:'12px 16px', borderRadius:'12px',
                  backgroundColor: msg.isUser ? C.deepBlue : (darkMode ? '#374151' : '#fff'),
                  color: msg.isUser ? '#fff' : (darkMode ? '#e5e7eb' : '#111827'),
                  boxShadow: darkMode ? 'none' : '0 2px 8px rgba(0,0,0,0.08)',
                  border: msg.isUser ? 'none' : `1px solid ${darkMode ? '#374151' : '#e5e7eb'}`,
                  fontSize:'15px', lineHeight:'1.5',
                }}>
                  {msg.isUser
                    ? msg.text
                    : msg.isThinking
                      ? (
                        <div style={{ display:'flex', alignItems:'center', gap:'8px' }}>
                          <div style={{
                            width:'8px', height:'8px', borderRadius:'50%',
                            backgroundColor: C.primary,
                            animation:'pulse 1.5s infinite ease-in-out',
                          }} />
                          <span style={{ fontStyle:'italic', opacity:0.8 }}>
                            {msg.thinkingText || 'Researching…'}
                          </span>
                        </div>
                      )
                      : (
                        <>
                          {msg.mode && (
                            <div style={{
                              display:'inline-flex', alignItems:'center', gap:'4px',
                              marginBottom:'8px', padding:'2px 8px', borderRadius:'10px',
                              fontSize:'11px', fontWeight:'600',
                              backgroundColor: msg.mode === 'fast' ? 'rgba(26,117,159,0.15)' : 'rgba(24,78,119,0.15)',
                              color: msg.mode === 'fast' ? C.primary : C.deepBlue,
                              border:`1px solid ${msg.mode === 'fast' ? 'rgba(26,117,159,0.3)' : 'rgba(24,78,119,0.3)'}`,
                            }}>
                              {msg.mode === 'fast' ? '⚡ Fast Mode' : '🧠 Thinking Mode'}
                            </div>
                          )}
                          {renderFormattedText(msg.text, darkMode)}
                          {msg.isStreaming && (
                            <span style={{
                              display:'inline-block',
                              width:'10px',
                              height:'1.1em',
                              marginLeft:'2px',
                              verticalAlign:'bottom',
                              borderRight:`2px solid ${darkMode ? '#f8fafc' : '#0f172a'}`,
                              animation:'blinkCursor 0.9s steps(1) infinite',
                            }} />
                          )}
                        </>
                      )
                  }
                </div>

                {/* Sources */}
                {!msg.isUser && msg.sources?.length > 0 && (
                  <div style={{
                    marginTop:'8px', padding:'10px 12px', borderRadius:'8px',
                    backgroundColor: darkMode ? '#1f2937' : '#f9fafb',
                    border:`1px solid ${darkMode ? '#374151' : '#e5e7eb'}`,
                    fontSize:'12px',
                  }}>
                    <div style={{ display:'flex', justifyContent:'space-between', alignItems:'center', marginBottom:'6px' }}>
                      <span style={{ fontWeight:'600', color: darkMode ? '#9ca3af' : '#6b7280' }}>
                        📚 Sources ({msg.sources.length})
                      </span>
                      <button onClick={() => { setCurrentSources(msg.sources); setShowSrcPanel(true); }} style={{
                        padding:'3px 8px', backgroundColor:'transparent',
                        border:`1px solid ${darkMode ? '#4b5563' : '#d1d5db'}`,
                        borderRadius:'4px', fontSize:'11px', cursor:'pointer',
                        color: darkMode ? '#9ca3af' : '#6b7280',
                      }}>View Details</button>
                    </div>
                    <div style={{ display:'flex', flexWrap:'wrap', gap:'6px' }}>
                      {msg.sources.slice(0,4).map((s,i) => (
                        <span key={i} style={{
                          padding:'3px 8px', borderRadius:'4px', fontSize:'11px',
                          backgroundColor: C.uiGreen,
                          color:'#fff',
                        }}>{s.filename} p{s.page}</span>
                      ))}
                      {msg.sources.length > 4 && (
                        <span style={{ padding:'3px 8px', borderRadius:'4px', fontSize:'11px', fontStyle:'italic', backgroundColor:C.uiGreen, color:'#fff' }}>
                          +{msg.sources.length - 4} more
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>
              {msg.isUser && (
                <div style={{
                  width:'36px', height:'36px', minWidth:'36px', borderRadius:'50%',
                  backgroundColor: C.deepBlue, display:'flex', alignItems:'center',
                  justifyContent:'center', color:'#fff', fontSize:'16px', flexShrink:0,
                }}>👤</div>
              )}
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {/* Input area */}
        <div style={{
          position:'sticky', bottom:0, zIndex:20,
          padding:'16px 32px 24px', display:'flex', flexDirection:'column', alignItems:'center',
          background: darkMode
            ? 'linear-gradient(to top, rgba(15,23,42,0.98), rgba(15,23,42,0.88), rgba(15,23,42,0))'
            : 'linear-gradient(to top, rgba(248,250,252,0.98), rgba(248,250,252,0.9), rgba(248,250,252,0))',
        }}>
          <div style={{ fontSize:'12px', color:'#64748b', marginBottom:'10px' }}>
            🌿 Marsh Warden — Evidence-Based Wetland Conservation Decisions
          </div>
          <div style={{
            width:'100%', maxWidth:'800px',
            backgroundColor: darkMode ? '#1e293b' : '#fff',
            borderRadius:'40px', display:'flex', alignItems:'center', padding:'8px 16px',
            boxShadow:'0 10px 25px -5px rgba(0,0,0,0.1)', border:`1px solid ${darkMode ? '#334155' : '#e2e8f0'}`,
          }}>
            <textarea
              ref={inputRef}
              value={inputText}
              onChange={e => setInputText(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading || userCount >= 15}
              rows={1}
              placeholder={userCount >= 15 ? 'Message limit reached. Start a new chat.' : 'Ask about wetland conservation, policy, ecosystems…'}
              style={{
                flex:1, border:'none', outline:'none', resize:'none', padding:'10px 0',
                fontSize:'15px', background:'transparent',
                color: darkMode ? '#f1f5f9' : '#1e293b',
                fontFamily:'inherit', lineHeight:'1.5',
              }}
            />
            {/* Mode badge */}
            <div onClick={() => setSearchMode(s => s === 'fast' ? 'thinking' : 'fast')} style={{
              marginLeft:'8px', padding:'4px 10px', borderRadius:'12px', fontSize:'12px',
              fontWeight:'600', cursor:'pointer', userSelect:'none',
              backgroundColor:C.uiGreen,
              color:'#fff',
              border:`1px solid ${C.uiGreen}`,
            }}>{searchMode === 'fast' ? '⚡' : '🧠'}</div>
            {/* Send */}
            <button onClick={handleSendMessage}
              disabled={!inputText.trim() || isLoading || userCount >= 15}
              style={{
                width:'40px', height:'40px', borderRadius:'50%', border:'none',
                marginLeft:'8px', cursor:'pointer', display:'flex', alignItems:'center',
                justifyContent:'center', flexShrink:0, transition:'background-color 0.2s',
                backgroundColor: (!inputText.trim() || isLoading || userCount >= 15) ? 'rgba(63,165,127,0.45)' : C.uiGreen,
                color:'#fff',
              }}>
              <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" style={{ width:'18px', height:'18px' }}>
                <path d="M3.478 2.404a.75.75 0 00-.926.941l2.432 7.905H13.5a.75.75 0 010 1.5H4.984l-2.432 7.905a.75.75 0 00.926.94 60.519 60.519 0 0018.445-8.986.75.75 0 000-1.218A60.517 60.517 0 003.478 2.404z"/>
              </svg>
            </button>
          </div>
        </div>
      </div>

      <style>{`
        @keyframes blinkCursor {
          0%, 49% { opacity:1; }
          50%, 100% { opacity:0; }
        }
        @keyframes headerReveal {
          0% { opacity:0; transform:translateY(18px) scale(0.985); }
          100% { opacity:1; transform:translateY(0) scale(1); }
        }
        @keyframes headerShadeFlow {
          0% { box-shadow:0 18px 36px rgba(47,143,109,0.18); filter:brightness(1); }
          50% { box-shadow:0 24px 48px rgba(47,143,109,0.28); filter:brightness(1.03); }
          100% { box-shadow:0 18px 36px rgba(47,143,109,0.18); filter:brightness(1); }
        }
        @keyframes buttonShadeFlow {
          0% { box-shadow:0 6px 14px rgba(47,143,109,0.10); filter:brightness(1); }
          50% { box-shadow:0 10px 22px rgba(47,143,109,0.18); filter:brightness(1.04); }
          100% { box-shadow:0 6px 14px rgba(47,143,109,0.10); filter:brightness(1); }
        }
        @keyframes pulse {
          0%   { transform:scale(0.8); opacity:0.5; }
          50%  { transform:scale(1.2); opacity:1; }
          100% { transform:scale(0.8); opacity:0.5; }
        }
        header {
          animation:headerReveal 420ms ease-out, headerShadeFlow 4.8s ease-in-out infinite;
        }
        header:hover {
          transform:translateY(-2px);
          box-shadow:0 20px 44px rgba(0,0,0,0.14);
          filter:saturate(1.04);
        }
        header:hover h1 {
          transform:translateY(-1px);
          letter-spacing:0.02em;
        }
        header:hover p {
          transform:translateY(-1px);
          opacity:1;
        }
        header:hover > div:first-child {
          transform:translateY(-1px);
          box-shadow:0 12px 26px rgba(63,165,127,0.34);
        }
        button {
          transition:transform 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease, border-color 0.2s ease, opacity 0.2s ease;
          animation:buttonShadeFlow 3.8s ease-in-out infinite;
        }
        button:hover:not(:disabled) {
          transform:translateY(-1px);
          box-shadow:0 10px 22px rgba(0,0,0,0.14);
        }
        button:active:not(:disabled) {
          transform:translateY(0);
          box-shadow:0 4px 10px rgba(0,0,0,0.12);
        }
        button:disabled {
          animation:none;
        }
        ::-webkit-scrollbar { width:6px; }
        ::-webkit-scrollbar-track { background:transparent; }
        ::-webkit-scrollbar-thumb { background:rgba(156,163,175,0.4); border-radius:3px; }
        textarea { line-height:1.5; }
        textarea:disabled { cursor:not-allowed; }
      `}</style>
    </div>
  );
}
