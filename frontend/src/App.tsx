import { useEffect, useState } from 'react'
import { fetchScene, readScene, type Scene } from './api'
import Train from './tabs/Train'
import Live from './tabs/Live'

type Tab = 'train' | 'live'

export default function App() {
  const [tab, setTab] = useState<Tab>('train')
  const [scene, setScene] = useState<Scene | null | undefined>(undefined) // undefined: still loading
  useEffect(() => {
    // the backend keeps the last trained scene; load it on startup if there is one
    fetchScene().then(blob => (blob ? readScene(blob) : null)).then(setScene).catch(err => 
      {console.error('Failed to load scene:', err)
        setScene(null)
      })
  }, [])
  return (
    <div className="app">
      <header>
        <h1>Splat Twin</h1>
        <nav>
          <button className={tab === 'train' ? 'on' : ''} onClick={() => setTab('train')}>Train</button>
          <button className={tab === 'live' ? 'on' : ''} onClick={() => setTab('live')}>Live</button>
        </nav>
      </header>
      <main>{tab === 'train' ? <Train scene={scene} onScene={setScene} /> : <Live scene={scene} onScene={setScene} />}</main>
    </div>
  )
}
