'use strict';
const byId = id => document.getElementById(id);
const value = id => byId(id).value;
const number = id => Number(value(id));
const results = byId('results');

function row(name, metric) {
  const item = document.createElement('div');
  item.className = 'row';
  const label = document.createElement('span');
  const score = document.createElement('b');
  label.textContent = name;
  score.textContent = metric;
  item.append(label, score);
  results.append(item);
}
function note(text) {
  const item = document.createElement('div');
  item.className = 'note';
  item.textContent = text;
  results.append(item);
}
function options(id, labels) {
  byId(id).replaceChildren(...labels.map(text => new Option(text, text)));
}


function features([title, id, genres, director, keywords]) {
  const mode = byId('mode')?.value;
  const tags = new Set(genres.toLowerCase().match(/\w+/g) || []);
  if (mode === 'Genres only') return tags;
  if (mode === 'Director only') return new Set(director ? ['@' + director] : []);
  if (director) tags.add('@' + director);
  for (const word of keywords.toLowerCase().match(/\w+/g) || []) tags.add('#' + word);
  return tags;
}

function filterMovies() {
  const query = value('query').trim().toLowerCase();
  const movies = data.filter(movie => movie[0].toLowerCase().includes(query));
  options('movie', movies.map(movie => movie[0]));
  byId('movie').disabled = !movies.length;
  if (!movies.length) {
    results.replaceChildren();
    note('No matches. Try a shorter title.');
  } else refresh();
}
byId('query').addEventListener('input', filterMovies);
options('movie', data.map(movie => movie[0]));
byId('movie').value = 'Inception (2010)';
byId('movie').addEventListener('change', refresh);
byId('mode')?.addEventListener('change', refresh);

function render() {
  const source = data.find(movie => movie[0] === value('movie'));
  if (!source) return note('No matches. Try a shorter title.');
  const tags = features(source);
  const matches = [];
  for (const movie of data) {
    if (movie === source) continue;
    const other = features(movie);
    let shared = 0;
    for (const tag of other) if (tags.has(tag)) shared++;
    if (shared) matches.push([movie, shared / Math.sqrt(tags.size * other.size)]);
  }
  note(source[0] + ' · ' + source[2]);
  matches.sort((a, b) => b[1] - a[1]);
  for (const [movie, score] of matches.slice(0, 5)) row(movie[0], score.toFixed(3));
  if (!matches.length) note('No shared features. Try another movie or matching method.');
}

function refresh() {
  results.replaceChildren();
  try {
    render();
  } catch (error) {
    results.replaceChildren();
    note('Unable to calculate results. Check the fields and reload the page.');
    console.error(error);
  }
}
byId('controls').addEventListener('submit', event => {
  event.preventDefault();
  refresh();
  if (window.innerWidth <= 760) results.parentElement.scrollIntoView({block: 'nearest'});
});
refresh();
