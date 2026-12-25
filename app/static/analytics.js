(() => {
  if (location.hostname !== 'chess-player-analyser-859165106671.us-central1.run.app' || window.gtag) return;

  const page = document.currentScript.dataset.page;
  const id = 'G-G7G5CNHQPS';
  window.dataLayer = window.dataLayer || [];
  function gtag() { window.dataLayer.push(arguments); }
  window.gtag = gtag;
  gtag('js', new Date());
  gtag('config', id, {
    page_location: location.origin + '/' + (page === 'index' ? '' : page),
    page_referrer: document.referrer ? new URL(document.referrer).origin : '',
    page_title: 'Marcus Lion Chess | ' + page,
    allow_google_signals: false,
    allow_ad_personalization_signals: false
  });

  const tag = document.createElement('script');
  tag.async = true;
  tag.referrerPolicy = 'no-referrer';
  tag.src = 'https://www.googletagmanager.com/gtag/js?id=' + id;
  document.head.appendChild(tag);
})();
