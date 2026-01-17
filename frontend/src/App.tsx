import { useState } from 'react'
import DetectionPage from './pages/DetectionPage'
import './App.css'

function App() {
  return (
    <div className="App">
      <header className="app-header">
        <h1>🚗 License Plate Detection</h1>
        <p>Powered by YOLOv8 Neural Network</p>
      </header>
      <main className="app-main">
        <DetectionPage />
      </main>
      <footer className="app-footer">
        <p>ML-powered license plate detection system</p>
      </footer>
    </div>
  )
}

export default App
