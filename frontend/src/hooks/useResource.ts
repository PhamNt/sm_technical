import { useEffect, useState } from 'react'
export function useResource<T>(fetcher: (signal: AbortSignal) => Promise<T>) {
  const [data, setData] = useState<T | null>(null), [error, setError] = useState(''), [retryKey, setRetryKey] = useState(0)
  useEffect(() => {
    const abort = new AbortController(); setData(null); setError('')
    fetcher(abort.signal).then(value => { if (!abort.signal.aborted) setData(value) }).catch(e => { if (!abort.signal.aborted) setError(e.message) })
    return () => abort.abort()
  }, [fetcher, retryKey])
  return { data, error, retry: () => setRetryKey(v => v + 1) }
}
