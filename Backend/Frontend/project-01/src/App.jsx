import './App.css'
import { useState, useEffect } from 'react';
import axios from 'axios';
const API_BASE = "http://127.0.0.1:8000";
function App() {
  const [ingestData, setIngestData] = useState({f1:0.5, f2:0.5, label:0})
  const [predictData,setPredictData]=useState({f1:0.5, f2:0.5})
  const [prediction,setPrediction]=useState(null);
  const [status,setStatus]=useState({
    total_data_point:0,
    replay_buffer_size:0,
    latest_version:"None",
    latest_loss:null
  });
  const [message,setMessage]=useState({text:"", type:""});
  const fetchstatus=async()=>{
    try{
      const res=await axios.get(`${API_BASE}/status`);
      setStatus(res.data)
    }catch(e){
      console.error("Failed to connect to backend", e);
    }
  };
  useEffect(()=>{
    fetchstatus();
    const interval=setInterval(fetchstatus,3000);
    return ()=>clearInterval(interval);
  }, []);
  const handleIngest=async(e)=>{
    e.preventDefault();
    try{
      await axios.post(`${API_BASE}/ingest`,{
        f1:parseFloat(ingestData.f1),
        f2: parseFloat(ingestData.f2),
        label:parseInt(ingestData.label),
      });
      setMessage({text: "Sample successfully ingested into SQL stream!", type: "success"});
      fetchstatus();
    }catch(e){
      setMessage({ text: "Failed to ingest data. Check backend.", type: "error" });
    }
  };
  const handleTrain=async()=>{
    try{
      const res=await axios.post(`${API_BASE}/train`);
      setMessage({ text: res.data.message || "Continual learning loop started!", type: "success" });
      fetchstatus();
    }catch(e){
      setMessage({ text: "Failed to trigger training loop.", type: "error" });
    }
  };
  const handlePredict=async(e)=>{
    e.preventDefault();
    try{
      const res=await axios.post(`${API_BASE}/predict`,{
        f1: parseFloat(predictData.f1),
        f2: parseFloat(predictData.f2),
      });
      setPrediction(res.data.prediction);
      setMessage({ text: "Inference computed successfully!", type: "success" });
    }catch(e){
      setPrediction(null);
      setMessage({
        text:e.response?.data?.detail ||"Prediction error. Make sure model is trained.",
        type:"error"
      });
    }
  };
  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6 sm:p-10 font-sans">
      <div className="max-w-5xl mx-auto space-y-8">
        <header className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-6">
          <div>
            <h1 className="text-3xl font-extrabold tracking-tight text-white">Continual Learning System</h1>
            <p className="text-sm text-slate-400 mt-1">Desktop Engine • React + FastAPI + PyTorch Replay Buffer</p>
          </div>
          <div className="flex items-center gap-2 self-start sm:self-auto bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-full text-xs font-medium text-emerald-400">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping" />
            Backend Connected (3s Sync)
          </div>
        </header>
        {message.text && (
          <div className={`p-4 rounded-xl border text-sm font-medium transition-all ${
            message.type === "success" 
              ? "bg-emerald-950/40 border-emerald-800/80 text-emerald-300" 
              : "bg-rose-950/40 border-rose-800/80 text-rose-300"
          }`}>
            {message.text}
          </div>
        )}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Total Stream Data</span>
            <p className="text-3xl font-extrabold text-white mt-2">{status.total_data_points || 0}</p>
          </div>
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Replay Memory</span>
            <p className="text-3xl font-extrabold text-indigo-400 mt-2">{status.replay_buffer_size || 0}</p>
          </div>
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Active Weights</span>
            <p className="text-3xl font-extrabold text-amber-400 mt-2">{status.latest_version || "None"}</p>
          </div>
          <div className="bg-slate-900 border border-slate-800 p-5 rounded-2xl">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Latest Loss</span>
            <p className="text-3xl font-extrabold text-emerald-400 mt-2">
              {status.latest_loss !== null && status.latest_loss !== undefined ? status.latest_loss.toFixed(4) : "N/A"}
            </p>
          </div>
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-5">
            <div>
              <h2 className="text-xl font-bold text-white">1. Stream Ingestion</h2>
              <p className="text-xs text-slate-400 mt-0.5">Log custom feature combinations directly into SQL table.</p>
            </div>
            <form onSubmit={handleIngest} className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">Feature 1 (f1)</label>
                <input
                  type="number"
                  step="0.01"
                  value={ingestData.f1}
                  onChange={(e) => setIngestData({ ...ingestData, f1: e.target.value })}
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">Feature 2 (f2)</label>
                <input
                  type="number"
                  step="0.01"
                  value={ingestData.f2}
                  onChange={(e) => setIngestData({ ...ingestData, f2: e.target.value })}
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500"
                  required
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">Target Label Class</label>
                <select
                  value={ingestData.label}
                  onChange={(e) => setIngestData({ ...ingestData, label: e.target.value })}
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-white focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500"
                >
                  <option value={0}>Class 0</option>
                  <option value={1}>Class 1</option>
                </select>
              </div>
              <button
                type="submit"
                className="w-full bg-indigo-600 hover:bg-indigo-500 text-white font-semibold py-2.5 rounded-xl transition cursor-pointer shadow-lg shadow-indigo-600/20"
              >
                Log Data Sample
              </button>
            </form>
          </div>
          <div className="space-y-8">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4">
              <div>
                <h2 className="text-xl font-bold text-white">2. Continuous Retrain Engine</h2>
                <p className="text-xs text-slate-400 mt-0.5">Mixes incoming stream items with historical replay buffer samples.</p>
              </div>
              <button
                onClick={handleTrain}
                className="w-full bg-amber-600 hover:bg-amber-500 text-white font-semibold py-2.5 rounded-xl transition cursor-pointer shadow-lg shadow-amber-600/20"
              >
                Trigger Incremental Training Step
              </button>
            </div>
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-5">
              <div>
                <h2 className="text-xl font-bold text-white">3. Model Prediction Test</h2>
                <p className="text-xs text-slate-400 mt-0.5">Evaluate current `.pt` model weights against live inputs.</p>
              </div>
              <form onSubmit={handlePredict} className="space-y-4">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1">Predict f1</label>
                    <input
                      type="number"
                      step="0.01"
                      value={predictData.f1}
                      onChange={(e) => setPredictData({ ...predictData, f1: e.target.value })}
                      className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-emerald-500/50"
                      required
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1">Predict f2</label>
                    <input
                      type="number"
                      step="0.01"
                      value={predictData.f2}
                      onChange={(e) => setPredictData({ ...predictData, f2: e.target.value })}
                      className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-emerald-500/50"
                      required
                    />
                  </div>
                </div>
                <button
                  type="submit"
                  className="w-full bg-emerald-600 hover:bg-emerald-500 text-white font-semibold py-2.5 rounded-xl transition cursor-pointer shadow-lg shadow-emerald-600/20"
                >
                  Run Model Inference
                </button>
              </form>
              {prediction !== null && (
                <div className="p-4 bg-slate-950 border border-emerald-500/40 rounded-xl text-center space-y-1">
                  <span className="text-xs uppercase tracking-wider font-semibold text-slate-400">Classification Result</span>
                  <p className="text-2xl font-black text-emerald-400">Class {prediction}</p>
                </div>
              )}

            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;