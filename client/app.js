const el = id => document.getElementById(id)
const results = el('results')
const movie = el('movie')
const mode = el('mode')
let current, timer
async function refresh(search) {
  current?.abort()
  const signal = (current = new AbortController()).signal
  async function get(path) {
    const r = await fetch(path, {signal})
    if (!r.ok) throw Error(r.status === 404 ? 'stale' : 'API unavailable')
    return r.json()
  }
  results.textContent = 'Searching…'
  try {
    if (search) {
      movie.disabled = true
      const titles = await get('/api/films?q=' + encodeURIComponent(el('query').value))
      movie.replaceChildren(...titles.map(x => new Option(x.title, x.id)))
      movie.disabled = !titles.length
    }
    if (movie.disabled) { results.textContent = 'No titles found. Try another search.'; return }
    const metric = ['all','genres','director'][mode?.selectedIndex || 0]
    const rows = await get('/api/films/' + movie.value + '/matches?mode=' + metric)
    results.textContent = rows.length ? '' : 'This film has no shared tags in this mode. Try another matching mode.'
    for (const item of rows) {
      const line = document.createElement('div')
      line.className = 'row'
      const title = document.createElement('span'), score = document.createElement('b')
      title.textContent = item.title
      score.textContent = (item.score * 100).toFixed(1) + '%'
      line.append(title, score)
      results.append(line)
    }
  } catch (e) {
    if (signal.aborted) return
    if (e.message === 'stale') {
      movie.disabled = true
      results.textContent = 'This title is no longer available. Search again to refresh the catalog.'
    } else results.textContent = 'Could not load matches. Please retry.'
  }
}
el('query').oninput = () => { current?.abort(); clearTimeout(timer); timer=setTimeout(()=>refresh(true),200) }
movie.onchange = () => refresh(false)
if (mode) mode.onchange = movie.onchange
el('controls').onsubmit = e => { e.preventDefault(); refresh(movie.disabled) }
refresh(true)
