import { useState } from 'react'
import type { Scene } from './api'
import Train from './tabs/Train'
import Live from './tabs/Live'

type Tab = 'train' | 'live'

export default function App() {
  const [tab, setTab] = useState<Tab>('train')
  const [scene, setScene] = useState<Scene | null>(null)
  return (
    <div className="app">
      <header>
        <h1>Splat Twin</h1>
        <nav>
          <button className={tab === 'train' ? 'on' : ''} onClick={() => setTab('train')}>Train</button>
          <button className={tab === 'live' ? 'on' : ''} onClick={() => setTab('live')}>Live</button>
        </nav>
      </header>
      <main>{tab === 'train' ? <Train scene={scene} onScene={setScene} /> : <Live scene={scene} />}</main>
    </div>
  )
}
