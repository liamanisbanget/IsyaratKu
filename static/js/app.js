/* ============================================================================
 * IsyaratKu — Frontend SPA Logic
 * Mengelola navigasi SPA, webcam + WebSocket real-time (tanpa fake detection),
 * Web Speech API (id-ID), Kamus Isyarat, Riwayat Terjemahan, dan Pengaturan.
 * ============================================================================ */

(() => {
  'use strict';

  // --------------------------------------------------------------------------
  // Konstanta & Penyimpanan Lokal
  // --------------------------------------------------------------------------
  const STORAGE_KEYS = {
    SETTINGS: 'isyaratku_settings_v1',
    HISTORY: 'isyaratku_history_v1',
  };

  const DEPLOYED_BACKEND_URL =
    typeof window.__ISYARATKU_BACKEND_URL__ === 'string'
      ? window.__ISYARATKU_BACKEND_URL__.trim().replace(/\/+$/, '')
      : '';

  const DEFAULT_SETTINGS = {
    full_name: 'Pengguna IsyaratKu',
    institution: 'Umum',
    avatar_color: '#2D7A76',
    default_mode: 'BISINDO',
    tts_voice: '',
    tts_rate: 1.0,
    tts_pitch: 1.0,
    auto_speak: false,
    backend_url:
      DEPLOYED_BACKEND_URL ||
      (window.location.origin.startsWith('http')
        ? window.location.origin
        : 'http://localhost:8000'),
    model_path: 'models/isyarat_model.h5',
    confidence_threshold: 0.55,
  };

  const ROUTE_TITLES = {
    beranda: 'Beranda',
    penerjemah: 'Penerjemah Isyarat',
    kamus: 'Kamus Isyarat',
    riwayat: 'Riwayat Terjemahan',
    pengaturan: 'Pengaturan',
    dataset: 'Perekam Dataset',
  };

  const MONTHS_ID = [
    'Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun',
    'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des',
  ];

  // Koneksi 21 titik sendi tangan standar MediaPipe Hands
  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],       // Ibu jari
    [0, 5], [5, 6], [6, 7], [7, 8],       // Telunjuk
    [5, 9], [9, 10], [10, 11], [11, 12],  // Jari tengah
    [9, 13], [13, 14], [14, 15], [15, 16],// Jari manis
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Kelingking & telapak
  ];
  const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

  // --------------------------------------------------------------------------
  // Visual Kartu Kamus (Foto Asli A-Z + Kartu Visual Modern untuk Kata/Angka)
  // --------------------------------------------------------------------------
  function resolveDictionaryMedia(item) {
    const idKey = String(item.id || '').toLowerCase();
    const normalize = (entry) => {
      if (!entry) return null;
      if (typeof entry === 'string') {
        const isVid = /\.(mp4|webm|mov)(\?|$)/i.test(entry);
        return { url: entry, type: isVid ? 'video' : 'image' };
      }
      if (entry.url) return { url: entry.url, type: entry.type === 'video' ? 'video' : 'image' };
      return null;
    };

    const byId = normalize(state.customKamusImages[idKey]);
    if (byId) return byId;
    if (item.letterKey) {
      const byLetter = normalize(state.customKamusImages[item.letterKey.toLowerCase()]);
      if (byLetter) return byLetter;
    }
    return normalize(item.image);
  }

  function buildDictionaryVisual(item, isModal = false) {
    const media = resolveDictionaryMedia(item);
    if (media && media.type === 'video') {
      if (isModal) {
        return `
          <video
            src="${escapeHtml(media.url)}"
            controls
            autoplay
            loop
            playsinline
            class="h-full w-full bg-slate-950 object-contain"
          ></video>
        `;
      }
      const previewSrc = media.url.includes('#') ? media.url : `${media.url}#t=0.001`;
      return `
        <video
          src="${escapeHtml(previewSrc)}"
          autoplay
          loop
          muted
          playsinline
          preload="metadata"
          class="h-full w-full object-cover transition duration-300 group-hover:scale-105"
        ></video>
        <span class="pointer-events-none absolute bottom-2.5 left-2.5 inline-flex items-center gap-1 rounded-full border border-[#E5A9A9] bg-white/95 px-2.5 py-0.5 text-[10px] font-semibold text-[#B84562]">
          <i data-lucide="play" class="h-2.5 w-2.5 fill-current"></i>
          Video
        </span>
      `;
    }

    if (media && media.type === 'image') {
      return `
        <img
          src="${escapeHtml(media.url)}"
          alt="Peragaan bahasa isyarat ${escapeHtml(item.word)}"
          loading="lazy"
          class="h-full w-full object-cover transition duration-300 ${isModal ? '' : 'group-hover:scale-105'}"
        />
      `;
    }

    const isBisindo = item.system === 'BISINDO';
    const surfaceBg = isBisindo ? 'bg-[#ECF5F4]' : 'bg-[#FBF1F1]';
    const accentText = isBisindo ? 'text-[#2D7A76]' : 'text-[#B84562]';
    const bigGlyph = item.glyph || item.word.slice(0, 2).toUpperCase();
    const iconName = item.icon || 'hand';
    const subTag = item.motionHint || item.hands || '1 Tangan';

    return `
      <div class="relative flex h-full w-full flex-col items-center justify-center overflow-hidden ${surfaceBg} p-5">
        <div class="flex flex-col items-center text-center">
          <div class="mb-2.5 flex ${isModal ? 'h-16 w-16 rounded-2xl' : 'h-12 w-12 rounded-[12px]'} items-center justify-center border border-[#A7BCBD]/40 bg-white ${accentText}">
            ${
              item.isNumeric
                ? `<span class="font-heading ${isModal ? 'text-3xl' : 'text-2xl'} font-extrabold">${escapeHtml(bigGlyph)}</span>`
                : `<i data-lucide="${escapeHtml(iconName)}" class="${isModal ? 'h-7 w-7' : 'h-5 w-5'}"></i>`
            }
          </div>
          <span class="font-heading ${isModal ? 'text-xl' : 'text-base'} font-extrabold tracking-tight text-[#1E2F32]">${escapeHtml(item.word)}</span>
          <span class="mt-1 rounded-full border border-[#A7BCBD]/40 bg-white px-2.5 py-0.5 text-[11px] font-medium text-[#6E8184]">${escapeHtml(subTag)}</span>
        </div>
      </div>
    `;
  }

  // --------------------------------------------------------------------------
  // Data Kamus Isyarat Lengkap (40 Item: 26 Huruf BISINDO A-Z + 10 Sapaan + 4 Angka)
  // --------------------------------------------------------------------------
  const BISINDO_ALPHABET_META = [
    ['A', '2 Tangan', 'Pertemukan ujung telunjuk dan ibu jari kedua tangan membentuk segitiga huruf A.', [
      'Kepalkan jari tengah, manis, dan kelingking pada kedua tangan.',
      'Luruskan jari telunjuk dan ibu jari di kedua tangan.',
      'Temukan ujung kedua telunjuk di puncak atas dan kedua ibu jari di bagian bawah membentuk segitiga A.',
    ]],
    ['B', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu tempelkan tiga jari tangan kanan mendatar di sampingnya.', [
      'Tegakkan jari telunjuk tangan kiri lurus ke atas sebagai tiang huruf B.',
      'Luruskan jari telunjuk, tengah, dan manis tangan kanan secara mendatar.',
      'Tempelkan ketiga ujung jari tangan kanan pada sisi jari telunjuk kiri.',
    ]],
    ['C', '1 Tangan', 'Lengkungkan jari telunjuk dan ibu jari satu tangan membentuk siluet huruf C.', [
      'Angkat satu tangan setinggi bahu dengan sisi telapak menghadap depan.',
      'Lengkungkan keempat jari ke atas dan ibu jari ke bawah membentuk busur huruf C.',
      'Tahan pose stabil agar lengkungan C tampak jelas di kamera.',
    ]],
    ['D', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu tempelkan lengkungan huruf C tangan kanan di sisinya.', [
      'Tegakkan jari telunjuk kiri lurus ke atas sebagai garis vertikal D.',
      'Bentuk lengkungan huruf C dengan jari telunjuk dan ibu jari tangan kanan.',
      'Tempelkan ujung lengkungan tangan kanan ke jari telunjuk kiri membentuk huruf D.',
    ]],
    ['E', '1 Tangan', 'Luruskan tiga jari tangan kanan mendatar ke samping membentuk tiga garis huruf E.', [
      'Angkat tangan kanan setinggi dada atau pipi.',
      'Luruskan jari telunjuk, jari tengah, dan jari manis secara mendatar dan sedikit renggang.',
      'Lipat ibu jari dan kelingking ke dalam telapak tangan.',
    ]],
    ['F', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu tempelkan dua jari tangan kanan mendatar di bagian atas.', [
      'Tegakkan jari telunjuk kiri lurus ke atas.',
      'Luruskan jari telunjuk dan jari tengah tangan kanan secara mendatar.',
      'Tempelkan kedua jari kanan tersebut di bagian atas telunjuk kiri membentuk huruf F.',
    ]],
    ['G', '2 Tangan', 'Kepalkan kedua tangan lalu tumpuk dan tempelkan keduanya di depan dada.', [
      'Kepalkan kedua tangan dengan rileks dan rapat.',
      'Letakkan kepalan tangan kanan tepat di atas kepalan tangan kiri di depan dada.',
      'Tahan posisi kedua kepalan agar terlihat jelas sebagai satu kesatuan huruf G.',
    ]],
    ['H', '2 Tangan', 'Tegakkan kedua telunjuk sejajar lalu hubungkan bagian tengahnya dengan satu jari mendatar.', [
      'Tegakkan jari telunjuk kiri lurus ke atas di sisi kiri.',
      'Pada tangan kanan, tegakkan jari tengah ke atas dan luruskan jari telunjuk mendatar ke kiri.',
      'Tempelkan ujung telunjuk kanan ke bagian tengah telunjuk kiri membentuk huruf H.',
    ]],
    ['I', '1 Tangan', 'Acungkan jari kelingking tegak lurus ke atas sementara jari lainnya terlipat rapat.', [
      'Lipat jari telunjuk, tengah, manis, dan ibu jari ke dalam telapak tangan.',
      'Tegakkan jari kelingking lurus ke atas setinggi bahu.',
      'Hadapkan sisi depan tangan ke arah kamera.',
    ]],
    ['J', '1 Tangan', 'Acungkan jari kelingking lalu miringkan/tarik melengkung membentuk kait huruf J.', [
      'Mulai dari posisi jari kelingking tegak seperti huruf I.',
      'Miringkan pergelangan tangan dan tarik ujung kelingking melengkung ke bawah membentuk huruf J.',
      'Tahan sejenak di posisi akhir agar kamera menangkap bentuk J.',
    ]],
    ['K', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu tempelkan jari telunjuk kanan yang ditekuk di sisi tengahnya.', [
      'Tegakkan jari telunjuk kiri lurus ke atas.',
      'Tekuk jari telunjuk tangan kanan membentuk sudut lancip (<).',
      'Tempelkan sudut jari kanan tersebut di tengah telunjuk kiri membentuk huruf K.',
    ]],
    ['L', '1 Tangan', 'Tegakkan jari telunjuk ke atas dan rentangkan ibu jari ke samping membentuk sudut siku L.', [
      'Lipat jari tengah, manis, dan kelingking ke dalam telapak tangan.',
      'Luruskan jari telunjuk ke atas dan ibu jari mendatar ke samping membentuk sudut 90 derajat.',
      'Hadapkan telapak tangan lurus menghadap kamera.',
    ]],
    ['M', '2 Tangan', 'Tempelkan tiga jari tangan kanan secara miring ke bawah di atas telapak tangan kiri terbuka.', [
      'Buka telapak tangan kiri menghadap kamera dengan jari menghadap ke atas.',
      'Luruskan tiga jari tangan kanan (telunjuk, tengah, manis).',
      'Letakkan ketiga jari kanan tersebut menempel miring di atas telapak tangan kiri.',
    ]],
    ['N', '2 Tangan', 'Tempelkan dua jari tangan kanan secara miring di atas telapak tangan kiri terbuka.', [
      'Buka telapak tangan kiri menghadap kamera.',
      'Luruskan dua jari tangan kanan (telunjuk dan jari tengah).',
      'Letakkan kedua jari kanan tersebut menempel di atas telapak tangan kiri.',
    ]],
    ['O', '1 Tangan', 'Pertemukan ujung jari telunjuk dan ibu jari membentuk lingkaran penuh huruf O.', [
      'Angkat satu tangan setinggi bahu menghadap kamera.',
      'Temukan ujung ibu jari dengan ujung jari telunjuk hingga membentuk lingkaran bulat O.',
      'Biarkan jari lainnya rileks terbuka atau sedikit melengkung agar bentuk lingkaran jelas.',
    ]],
    ['P', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu tempelkan telunjuk dan ibu jari kanan di sisi atasnya.', [
      'Tegakkan jari telunjuk kiri lurus ke atas sebagai tiang huruf P.',
      'Bentuk lengkungan kecil dengan telunjuk dan ibu jari tangan kanan.',
      'Tempelkan di bagian atas jari telunjuk kiri sehingga menyerupai kepala huruf P.',
    ]],
    ['Q', '2 Tangan', 'Bentuk lingkaran O pada satu tangan lalu tempelkan ujung telunjuk tangan lain di bagian bawah.', [
      'Bentuk lingkaran O menggunakan ibu jari dan telunjuk tangan kanan.',
      'Luruskan jari telunjuk tangan kiri.',
      'Tempelkan ujung telunjuk kiri di sisi bawah lingkaran O sebagai ekor huruf Q.',
    ]],
    ['R', '1 Tangan', 'Luruskan jari telunjuk lalu tekuk/silangkan jari tengah di sampingnya membentuk lengkungan R.', [
      'Angkat satu tangan di depan dada menghadap kamera.',
      'Luruskan jari telunjuk ke atas dan lengkungkan jari tengah menyilang/menopang di sisi telunjuk.',
      'Lipat jari manis dan kelingking ke dalam telapak tangan.',
    ]],
    ['S', '2 Tangan', 'Lengkungkan kedua tangan menyerupai huruf C terbalik lalu pertemukan ujungnya membentuk S.', [
      'Bentuk lengkungan setengah lingkaran (seperti C) pada kedua tangan.',
      'Posisikan tangan kanan sedikit di atas tangan kiri secara berlawanan arah.',
      'Pertemukan ujung lengkungan keduanya di tengah sehingga membentuk siluet huruf S.',
    ]],
    ['T', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu letakkan jari telunjuk kanan mendatar tepat di atas ujungnya.', [
      'Tegakkan jari telunjuk kiri lurus ke atas.',
      'Luruskan jari telunjuk kanan secara horizontal (mendatar).',
      'Letakkan telunjuk kanan tepat di atas ujung telunjuk kiri membentuk huruf T.',
    ]],
    ['U', '1 Tangan', 'Angkat jari telunjuk dan ibu jari melengkung ke atas membentuk siluet huruf U.', [
      'Lipat jari tengah, manis, dan kelingking ke dalam telapak tangan.',
      'Arahkan telunjuk dan ibu jari membuka ke atas membentuk cekungan seperti huruf U.',
      'Hadapkan sisi depan tangan menghadap kamera.',
    ]],
    ['V', '1 Tangan', 'Acungkan jari telunjuk dan jari tengah terbuka membentuk huruf V (pose peace).', [
      'Lipat jari manis dan kelingking ke dalam telapak, ditahan oleh ibu jari.',
      'Tegakkan jari telunjuk dan jari tengah sedikit merenggang membentuk huruf V.',
      'Hadapkan telapak tangan lurus ke arah kamera.',
    ]],
    ['W', '2 Tangan', 'Buka telunjuk dan ibu jari kedua tangan lalu pertemukan di tengah membentuk dua puncak W.', [
      'Buka jari telunjuk, kelingking, dan ibu jari pada kedua tangan.',
      'Arahkan kedua telapak tangan menghadap kamera dengan posisi miring ke atas.',
      'Temukan ujung jari di bagian tengah sehingga terbentuk siluet huruf W.',
    ]],
    ['X', '2 Tangan', 'Luruskan kedua jari telunjuk lalu silangkan keduanya di bagian tengah membentuk tanda X.', [
      'Kepalkan jari lainnya dan luruskan jari telunjuk pada kedua tangan.',
      'Arahkan kedua telunjuk miring berlawanan di depan dada.',
      'Silangkan keduanya tepat di bagian tengah membentuk huruf X.',
    ]],
    ['Y', '2 Tangan', 'Tegakkan jari telunjuk kiri lalu tumpangkan bentuk V tangan kanan di bagian atasnya.', [
      'Tegakkan jari telunjuk tangan kiri sebagai kaki huruf Y.',
      'Buka ibu jari dan jari telunjuk tangan kanan membentuk cabang V.',
      'Letakkan pangkal cabang V tersebut tepat di atas ujung telunjuk kiri membentuk huruf Y.',
    ]],
    ['Z', '2 Tangan', 'Bentuk garis atas datar dengan telapak tangan kanan dan garis miring/bawah membentuk huruf Z.', [
      'Rapatkan keempat jari tangan kanan secara mendatar menghadap ke bawah seperti atap huruf Z.',
      'Gunakan tangan kiri (atau gerakan diagonal) di bagian bawah untuk membentuk garis bawah huruf Z.',
      'Pastikan bentuk telapak atas yang rata tampak jelas di kamera.',
    ]],
  ];

  const DICTIONARY_ITEMS = [
    ...BISINDO_ALPHABET_META.map(([letter, hands, shortDesc, steps]) => ({
      id: `huruf-${letter.toLowerCase()}`,
      word: `Huruf ${letter}`,
      speakWord: letter,
      aiLabel: letter,
      letterKey: letter,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands,
      image: `/static/images/kamus/${letter.toLowerCase()}.jpg`,
      shortDesc,
      steps,
    })),
    {
      id: 'halo',
      word: 'Halo',
      speakWord: 'Halo',
      aiLabel: 'Halo',
      system: 'BISINDO',
      category: 'Sapaan & Sehari-hari',
      hands: '1 Tangan',
      icon: 'hand',
      motionHint: 'Lambaian Ramah',
      visualTheme: 'from-[#2563EB] via-[#3B82F6] to-[#6366F1]',
      shortDesc: 'Angkat satu tangan setinggi bahu dengan telapak terbuka lalu lambaikan perlahan.',
      steps: [
        'Buka kelima jari tangan kanan dengan rileks menghadap ke lawan bicara.',
        'Angkat posisi tangan setinggi bahu atau sejajar pipi.',
        'Gerakkan pergelangan tangan ke kiri dan kanan sebanyak 2 kali disertai senyuman ramah.',
      ],
    },
    {
      id: 'terima-kasih',
      word: 'Terima Kasih',
      speakWord: 'Terima Kasih',
      aiLabel: 'Terima Kasih',
      system: 'BISINDO',
      category: 'Sapaan & Sehari-hari',
      hands: '1 Tangan',
      icon: 'heart-handshake',
      motionHint: 'Dari Dagu ke Depan',
      visualTheme: 'from-[#0EA5E9] via-[#2563EB] to-[#4F46E5]',
      shortDesc: 'Sentuh dagu dengan ujung jari tangan datar lalu gerakkan menjauh ke depan bawah.',
      steps: [
        'Rapatkan jari-jari tangan kanan dengan telapak menghadap ke arah wajah.',
        'Dekatkan ujung jari tepat di bawah bibir atau dagu.',
        'Gerakkan tangan lurus ke depan mengarah ke lawan bicara sebagai bentuk apresiasi.',
      ],
    },
    {
      id: 'tolong',
      word: 'Tolong',
      speakWord: 'Tolong',
      aiLabel: 'Tolong',
      system: 'SIBI',
      category: 'Sapaan & Sehari-hari',
      hands: '2 Tangan',
      icon: 'life-buoy',
      motionHint: 'Angkat ke Dada',
      visualTheme: 'from-[#7C3AED] via-[#8B5CF6] to-[#6366F1]',
      shortDesc: 'Letakkan kepalan tangan dengan ibu jari tegak di atas telapak tangan lain lalu angkat.',
      steps: [
        'Buka telapak tangan kiri menghadap ke atas di depan perut.',
        'Kepalkan tangan kanan dengan ibu jari menghadap ke atas lalu letakkan di atas telapak tangan kiri.',
        'Angkat kedua tangan bersamaan ke arah dada secara halus.',
      ],
    },
    {
      id: 'maaf',
      word: 'Maaf',
      speakWord: 'Maaf',
      aiLabel: 'Maaf',
      system: 'BISINDO',
      category: 'Sapaan & Sehari-hari',
      hands: '1 Tangan',
      icon: 'smile',
      motionHint: 'Putar di Dada',
      visualTheme: 'from-[#059669] via-[#10B981] to-[#0D9488]',
      shortDesc: 'Kepalkan tangan di depan dada lalu putar perlahan searah jarum jam.',
      steps: [
        'Bentuk kepalan tangan kanan yang lembut dengan ibu jari di sisi luar.',
        'Letakkan kepalan tangan tepat di bagian tengah dada.',
        'Putar melingkar perlahan sebanyak 1–2 putaran disertai ekspresi wajah tulus.',
      ],
    },
    {
      id: 'sama-sama',
      word: 'Sama-Sama',
      speakWord: 'Sama-Sama',
      aiLabel: 'sama-sama',
      system: 'SIBI',
      category: 'Sapaan & Sehari-hari',
      hands: '2 Tangan',
      icon: 'smile',
      motionHint: 'Buka ke Samping',
      visualTheme: 'from-[#4F46E5] via-[#6366F1] to-[#8B5CF6]',
      shortDesc: 'Buka kedua telapak tangan ke depan lalu gerakkan melengkung ke samping secara ramah.',
      steps: [
        'Posisikan kedua telapak tangan terbuka di depan dada.',
        'Gerakkan kedua tangan sedikit ke depan lalu membuka ke samping secara halus.',
        'Sertai anggukan kepala ringan sebagai respons balasan atas ucapan terima kasih.',
      ],
    },
    {
      id: 'apa-kabar',
      word: 'Apa / Apa Kabar?',
      speakWord: 'Apa Kabar?',
      aiLabel: 'apa',
      system: 'BISINDO',
      category: 'Sapaan & Sehari-hari',
      hands: '2 Tangan',
      icon: 'message-circle-question',
      motionHint: 'Putar Telapak Terbuka',
      visualTheme: 'from-[#0284C7] via-[#0EA5E9] to-[#38BDF8]',
      shortDesc: 'Hadapkan kedua punggung tangan lalu putar terbuka ke atas dengan ekspresi bertanya.',
      steps: [
        'Dekatkan kedua tangan di depan dada dengan jari sedikit melengkung.',
        'Putar kedua pergelangan tangan secara bersamaan hingga telapak menghadap ke atas.',
        'Naikkan alis sedikit untuk menegaskan intonasi pertanyaan.',
      ],
    },
    {
      id: 'saya',
      word: 'Saya',
      speakWord: 'Saya',
      system: 'BISINDO',
      category: 'Sapaan & Sehari-hari',
      hands: '1 Tangan',
      icon: 'user',
      motionHint: 'Tunjuk Dada Sendiri',
      visualTheme: 'from-[#1D4ED8] via-[#2563EB] to-[#3B82F6]',
      shortDesc: 'Arahkan jari telunjuk atau telapak tangan menyentuh bagian tengah dada sendiri.',
      steps: [
        'Luruskan jari telunjuk kanan (jari lainnya dilipat rileks).',
        'Arahkan ujung jari telunjuk menunjuk ke bagian tengah dada Anda sendiri.',
        'Tahan sejenak agar lawan bicara menangkap subjek kalimat dengan jelas.',
      ],
    },
    {
      id: 'kamu',
      word: 'Kamu',
      speakWord: 'Kamu',
      system: 'SIBI',
      category: 'Sapaan & Sehari-hari',
      hands: '1 Tangan',
      icon: 'arrow-up-right',
      motionHint: 'Tunjuk Lawan Bicara',
      visualTheme: 'from-[#6D28D9] via-[#7C3AED] to-[#8B5CF6]',
      shortDesc: 'Arahkan jari telunjuk secara sopan lurus ke depan menuju lawan bicara.',
      steps: [
        'Kepalkan jari tengah, manis, dan kelingking sambil meluruskan jari telunjuk.',
        'Arahkan jari telunjuk setinggi dada lurus ke arah lawan bicara.',
        'Jaga kontak mata agar konteks percakapan terasa sopan dan komunikatif.',
      ],
    },
    {
      id: 'cinta',
      word: 'Cinta / Sayang',
      speakWord: 'Cinta',
      system: 'BISINDO',
      category: 'Sapaan & Sehari-hari',
      hands: '2 Tangan',
      icon: 'heart',
      motionHint: 'Silangkan Lengan di Dada',
      visualTheme: 'from-[#DB2777] via-[#E11D48] to-[#F43F5E]',
      shortDesc: 'Silangkan kedua lengan di depan dada seperti gerakan memeluk diri sendiri.',
      steps: [
        'Buka atau kepalkan kedua tangan secara lembut.',
        'Silangkan kedua lengan membentuk huruf X di depan dada.',
        'Tekan perlahan ke arah dada disertai ekspresi hangat.',
      ],
    },
    {
      id: 'selamat-pagi',
      word: 'Selamat Pagi',
      speakWord: 'Selamat Pagi',
      system: 'SIBI',
      category: 'Sapaan & Sehari-hari',
      hands: '2 Tangan',
      icon: 'sunrise',
      motionHint: 'Seperti Matahari Terbit',
      visualTheme: 'from-[#D97706] via-[#F59E0B] to-[#EA580C]',
      shortDesc: 'Angkat lengan kanan perlahan dari bawah lengan kiri seperti matahari terbit.',
      steps: [
        'Rentangkan lengan kiri secara horizontal di depan dada sebagai garis cakrawala.',
        'Letakkan tangan kanan terbuka di bawah siku lengan kiri.',
        'Angkat lengan kanan perlahan ke atas seperti gerakan matahari terbit.',
      ],
    },
    {
      id: 'angka-1',
      word: 'Angka 1',
      speakWord: 'Satu',
      glyph: '1',
      isNumeric: true,
      system: 'SIBI',
      category: 'Alfabet & Angka',
      hands: '1 Tangan',
      motionHint: '1 Jari Telunjuk Tegak',
      visualTheme: 'from-[#1E40AF] via-[#2563EB] to-[#3B82F6]',
      shortDesc: 'Acungkan jari telunjuk lurus ke atas sementara jari lainnya terlipat rapat.',
      steps: [
        'Kepalkan jari tengah, manis, dan kelingking ke dalam telapak tangan.',
        'Tahan dengan ibu jari di atas jari tengah.',
        'Angkat jari telunjuk tegak lurus ke atas.',
      ],
    },
    {
      id: 'angka-2',
      word: 'Angka 2',
      speakWord: 'Dua',
      glyph: '2',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '1 Tangan',
      motionHint: '2 Jari Membentuk V',
      visualTheme: 'from-[#2D7A76] via-[#4F46E5] to-[#6366F1]',
      shortDesc: 'Angkat jari telunjuk dan jari tengah membentuk huruf V menghadap ke depan.',
      steps: [
        'Lipat jari manis dan kelingking ke telapak tangan, ditahan oleh ibu jari.',
        'Tegakkan jari telunjuk dan jari tengah sedikit renggang membentuk huruf V.',
        'Hadapkan telapak tangan ke arah kamera.',
      ],
    },
    {
      id: 'angka-3',
      word: 'Angka 3',
      speakWord: 'Tiga',
      glyph: '3',
      isNumeric: true,
      system: 'SIBI',
      category: 'Alfabet & Angka',
      hands: '1 Tangan',
      motionHint: '3 Jari Tegak Terbuka',
      visualTheme: 'from-[#6D28D9] via-[#7C3AED] to-[#8B5CF6]',
      shortDesc: 'Tegakkan jari telunjuk, jari tengah, dan jari manis secara jelas menghadap kamera.',
      steps: [
        'Lipat jari kelingking dan tahan ujungnya dengan ibu jari.',
        'Tegakkan jari telunjuk, tengah, dan manis sedikit terbuka agar mudah dibedakan.',
        'Posisikan tangan stabil setinggi dada di depan kamera.',
      ],
    },
    {
      id: 'angka-4',
      word: 'Angka 4',
      speakWord: 'Empat',
      glyph: '4',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '1 Tangan',
      motionHint: '4 Jari Tegak, Jempol Lipat',
      visualTheme: 'from-[#0F766E] via-[#0D9488] to-[#14B8A6]',
      shortDesc: 'Tegakkan empat jari (telunjuk hingga kelingking) sementara ibu jari dilipat ke telapak.',
      steps: [
        'Lipat ibu jari melintang masuk ke bagian tengah telapak tangan.',
        'Tegakkan jari telunjuk, tengah, manis, dan kelingking sedikit renggang ke atas.',
        'Hadapkan telapak tangan menghadap kamera.',
      ],
    },
    {
      id: 'angka-5',
      word: 'Angka 5',
      speakWord: 'Lima',
      glyph: '5',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '1 Tangan',
      motionHint: '5 Jari Terbuka Lebar',
      visualTheme: 'from-[#2D7A76] via-[#059669] to-[#10B981]',
      shortDesc: 'Buka kelima jari (ibu jari hingga kelingking) secara lebar menghadap ke depan.',
      steps: [
        'Angkat satu tangan setinggi dada atau bahu.',
        'Rentangkan kelima jari terbuka dan terpisah dengan jelas.',
        'Hadapkan telapak tangan lurus ke arah kamera.',
      ],
    },
    {
      id: 'angka-6',
      word: 'Angka 6',
      speakWord: 'Enam',
      glyph: '6',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '2 Tangan',
      motionHint: '5 Jari + 1 Jari (atau SIBI Jempol-Kelingking)',
      visualTheme: 'from-[#0369A1] via-[#0284C7] to-[#0EA5E9]',
      shortDesc: 'Tunjukkan 5 jari terbuka di satu tangan dan 1 jari telunjuk tegak di tangan lainnya (BISINDO).',
      steps: [
        'Buka kelima jari tangan kiri menghadap kamera (menunjukkan 5).',
        'Tegakkan 1 jari telunjuk pada tangan kanan di sampingnya.',
        'Variasi SIBI 1 tangan: pertemukan ujung ibu jari dengan ujung kelingking, 3 jari lain tegak.',
      ],
    },
    {
      id: 'angka-7',
      word: 'Angka 7',
      speakWord: 'Tujuh',
      glyph: '7',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '2 Tangan',
      motionHint: '5 Jari + 2 Jari',
      visualTheme: 'from-[#1D4ED8] via-[#2563EB] to-[#6366F1]',
      shortDesc: 'Tunjukkan 5 jari terbuka di satu tangan dan 2 jari (telunjuk + tengah) di tangan lainnya.',
      steps: [
        'Buka kelima jari tangan kiri menghadap kamera (menunjukkan 5).',
        'Tegakkan jari telunjuk dan jari tengah tangan kanan di sampingnya.',
        'Variasi SIBI 1 tangan: pertemukan ujung ibu jari dengan ujung jari manis, 3 jari lain tegak.',
      ],
    },
    {
      id: 'angka-8',
      word: 'Angka 8',
      speakWord: 'Delapan',
      glyph: '8',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '2 Tangan',
      motionHint: '5 Jari + 3 Jari',
      visualTheme: 'from-[#5B21B6] via-[#7C3AED] to-[#A855F7]',
      shortDesc: 'Tunjukkan 5 jari terbuka di satu tangan dan 3 jari tegak di tangan lainnya.',
      steps: [
        'Buka kelima jari tangan kiri menghadap kamera (menunjukkan 5).',
        'Tegakkan tiga jari (telunjuk, tengah, manis) pada tangan kanan di sampingnya.',
        'Variasi SIBI 1 tangan: pertemukan ujung ibu jari dengan ujung jari tengah, 3 jari lain tegak.',
      ],
    },
    {
      id: 'angka-9',
      word: 'Angka 9',
      speakWord: 'Sembilan',
      glyph: '9',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '2 Tangan',
      motionHint: '5 Jari + 4 Jari',
      visualTheme: 'from-[#BE185D] via-[#DB2777] to-[#EC4899]',
      shortDesc: 'Tunjukkan 5 jari terbuka di satu tangan dan 4 jari tegak di tangan lainnya.',
      steps: [
        'Buka kelima jari tangan kiri menghadap kamera (menunjukkan 5).',
        'Tegakkan empat jari (telunjuk hingga kelingking) pada tangan kanan di sampingnya.',
        'Variasi SIBI 1 tangan: pertemukan ujung ibu jari dengan ujung telunjuk, 3 jari lain tegak.',
      ],
    },
    {
      id: 'angka-10',
      word: 'Angka 10',
      speakWord: 'Sepuluh',
      glyph: '10',
      isNumeric: true,
      system: 'BISINDO',
      category: 'Alfabet & Angka',
      hands: '2 Tangan',
      motionHint: '10 Jari Terbuka Lebar',
      visualTheme: 'from-[#B45309] via-[#D97706] to-[#F59E0B]',
      shortDesc: 'Buka seluruh sepuluh jari pada kedua telapak tangan menghadap ke depan (BISINDO).',
      steps: [
        'Angkat kedua tangan sejajar di depan dada.',
        'Buka seluruh sepuluh jari dengan jelas menghadap kamera.',
        'Variasi SIBI 1 tangan: acungkan ibu jari ke atas lalu goyangkan pergelangan tangan ringan.',
      ],
    },
  ];

  // --------------------------------------------------------------------------
  // State Aplikasi
  // --------------------------------------------------------------------------
  const state = {
    currentRoute: 'beranda',
    settings: { ...DEFAULT_SETTINGS },
    activeMode: 'BISINDO',
    history: [],
    backendOnline: false,
    browserAiMode: false,
    browserAiReady: false,
    browserAiLoading: false,
    browserAiTimer: null,
    browserAiBusy: false,
    modelLoaded: false,
    modelFile: null,
    modelLabels: new Set(),
    mediapipeReady: false,
    cameraActive: false,
    mediaStream: null,
    ws: null,
    wsConnected: false,
    wsInFlight: false,
    wsLastSentAt: 0,
    showHandSensor: true,
    frameTimer: null,
    healthTimer: null,
    lastPredictedLabel: '',
    lastPredictedAt: 0,
    predictionBuffer: [],
    dictFilter: 'Semua',
    dictQuery: '',
    dictFilteredIds: [],
    customKamusImages: {
      'halo': { url: '/static/images/kamus/halo.mp4', type: 'video' },
      'terima-kasih': { url: '/static/images/kamus/terima-kasih.mp4', type: 'video' },
      'tolong': { url: '/static/images/kamus/tolong.jpeg', type: 'image' },
      'maaf': { url: '/static/images/kamus/maaf.mp4', type: 'video' },
      'sama-sama': { url: '/static/images/kamus/sama-sama.mp4', type: 'video' },
      'apa-kabar': { url: '/static/images/kamus/apa-kabar.mp4', type: 'video' },
      'saya': { url: '/static/images/kamus/saya.jpeg', type: 'image' },
      'kamu': { url: '/static/images/kamus/kamu.mp4', type: 'video' },
      'cinta': { url: '/static/images/kamus/cinta.jpeg', type: 'image' },
      'selamat-pagi': { url: '/static/images/kamus/selamat-pagi.mp4', type: 'video' },
      'angka-1': { url: '/static/images/kamus/angka-1.jpeg', type: 'image' },
      'angka-2': { url: '/static/images/kamus/angka-2.jpeg', type: 'image' },
      'angka-3': { url: '/static/images/kamus/angka-3.jpeg', type: 'image' },
      'angka-4': { url: '/static/images/kamus/angka-4.jpeg', type: 'image' },
      'angka-5': { url: '/static/images/kamus/angka-5.jpeg', type: 'image' },
      'angka-6': { url: '/static/images/kamus/angka-6.jpeg', type: 'image' },
      'angka-7': { url: '/static/images/kamus/angka-7.jpeg', type: 'image' },
      'angka-8': { url: '/static/images/kamus/angka-8.jpeg', type: 'image' },
      'angka-9': { url: '/static/images/kamus/angka-9.jpeg', type: 'image' },
      'angka-10': { url: '/static/images/kamus/angka-10.jpeg', type: 'image' },
      ...(window.__ISYARATKU_STATIC_KAMUS_MEDIA__ && typeof window.__ISYARATKU_STATIC_KAMUS_MEDIA__ === 'object'
        ? window.__ISYARATKU_STATIC_KAMUS_MEDIA__
        : {}),
    },
    historyFilter: 'Semua',
    historyQuery: '',
    availableVoices: [],
    isSpeaking: false,
    activeModalItem: null,
    // State Autentikasi Admin (RBAC)
    isAdmin: false,
    adminUsername: null,
    pendingAdminRoute: null,
    // State halaman Admin Perekam Dataset (#dataset)
    datasetCamActive: false,
    datasetStream: null,
    datasetLoopTimer: null,
    datasetInFlight: false,
    datasetRecording: false,
    datasetRecordedFrames: [],
    datasetTargetFrames: 30,
    datasetSaving: false,
    datasetTraining: false,
  };

  // --------------------------------------------------------------------------
  // Utilitas Umum
  // --------------------------------------------------------------------------
  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function getInitials(name) {
    const parts = String(name || 'PI').trim().split(/\s+/).filter(Boolean);
    if (parts.length === 0) return 'PI';
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function formatTimestamp(isoString) {
    const d = new Date(isoString);
    if (Number.isNaN(d.getTime())) return '-';
    const dd = String(d.getDate()).padStart(2, '0');
    const mmm = MONTHS_ID[d.getMonth()] || '';
    const yyyy = d.getFullYear();
    const hh = String(d.getHours()).padStart(2, '0');
    const mm = String(d.getMinutes()).padStart(2, '0');
    return `${dd} ${mmm} ${yyyy}, ${hh}:${mm}`;
  }

  function getApiBaseUrl() {
    const pageOrigin = window.location.origin.startsWith('http')
      ? window.location.origin.replace(/\/+$/, '')
      : 'http://localhost:8000';
    const raw = (state.settings.backend_url || '').trim().replace(/\/+$/, '');
    const localHosts = new Set(['localhost', '127.0.0.1']);
    const isPageLocal = (() => {
      try {
        return localHosts.has(new URL(pageOrigin).hostname);
      } catch {
        return true;
      }
    })();

    // Jika dideploy di Vercel (non-localhost) dan env ISYARATKU_BACKEND_URL tersedia,
    // prioritaskan URL backend produksi bila pengaturan lokal masih kosong atau menunjuk localhost.
    if (!isPageLocal && DEPLOYED_BACKEND_URL) {
      if (!raw) return DEPLOYED_BACKEND_URL;
      try {
        const cfgHost = new URL(raw).hostname;
        if (localHosts.has(cfgHost) || raw === pageOrigin) {
          return DEPLOYED_BACKEND_URL;
        }
      } catch {
        return DEPLOYED_BACKEND_URL;
      }
    }

    if (!raw || !/^https?:\/\//i.test(raw)) return DEPLOYED_BACKEND_URL || pageOrigin;
    // Jika halaman dibuka di localhost/127.0.0.1 pada port sama, pakai origin halaman agar WebSocket tidak gagal CORS
    try {
      const cfg = new URL(raw);
      const cur = new URL(pageOrigin);
      if (localHosts.has(cfg.hostname) && localHosts.has(cur.hostname) && cfg.port === cur.port) {
        return pageOrigin;
      }
    } catch {
      return DEPLOYED_BACKEND_URL || pageOrigin;
    }
    return raw;
  }

  function getWsUrl() {
    const base = getApiBaseUrl();
    return `${base.replace(/^http/i, 'ws')}/ws/translate`;
  }

  function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const palette = {
      success: 'border-[#6BB1AD]/45 bg-[#ECF5F4] text-[#2D7A76]',
      warning: 'border-amber-200 bg-amber-50 text-amber-900',
      error: 'border-red-200 bg-[#FBF1F1] text-[#B84562]',
      info: 'border-[#6BB1AD] bg-white text-[#1E2F32]',
    };
    const iconName = {
      success: 'check-circle-2',
      warning: 'alert-triangle',
      error: 'x-circle',
      info: 'info',
    }[type] || 'info';
    const iconColor = {
      success: 'text-[#2D7A76]',
      warning: 'text-amber-600',
      error: 'text-[#B84562]',
      info: 'text-[#2D7A76]',
    }[type] || 'text-[#2D7A76]';

    const el = document.createElement('div');
    el.className = `toast-enter pointer-events-auto flex items-start gap-2.5 rounded-[12px] border px-4 py-3 text-sm font-medium ${palette[type] || palette.info}`;
    el.innerHTML = `
      <i data-lucide="${iconName}" class="mt-0.5 h-[18px] w-[18px] shrink-0 ${iconColor}"></i>
      <span class="leading-snug">${escapeHtml(message)}</span>
    `;
    container.appendChild(el);
    if (window.lucide) window.lucide.createIcons({ nodes: [el] });

    setTimeout(() => {
      el.style.transition = 'opacity 0.25s ease, transform 0.25s ease';
      el.style.opacity = '0';
      el.style.transform = 'translateY(8px)';
      setTimeout(() => el.remove(), 260);
    }, 3200);
  }

  // --------------------------------------------------------------------------
  // Navigasi SPA & Sidebar Drawer Mobile
  // --------------------------------------------------------------------------
  function openMobileSidebar() {
    document.getElementById('app-sidebar')?.classList.remove('-translate-x-full');
    document.getElementById('sidebar-backdrop')?.classList.remove('hidden');
    document.getElementById('sidebar-open-btn')?.setAttribute('aria-expanded', 'true');
  }

  function closeMobileSidebar() {
    document.getElementById('app-sidebar')?.classList.add('-translate-x-full');
    document.getElementById('sidebar-backdrop')?.classList.add('hidden');
    document.getElementById('sidebar-open-btn')?.setAttribute('aria-expanded', 'false');
  }

  function navigateTo(route, updateHash = true) {
    let validRoute = Object.prototype.hasOwnProperty.call(ROUTE_TITLES, route)
      ? route
      : 'beranda';

    // Lindungi halaman Admin (#dataset) agar tidak bisa dibuka pengguna umum
    if (validRoute === 'dataset' && !state.isAdmin) {
      state.pendingAdminRoute = 'dataset';
      validRoute = 'beranda';
      openAdminLoginModal('Halaman Perekam Dataset hanya dapat diakses oleh Admin.');
    }

    // Matikan kamera dataset otomatis jika admin berpindah keluar dari halaman dataset
    if (state.currentRoute === 'dataset' && validRoute !== 'dataset' && state.datasetCamActive) {
      stopDatasetCamera();
    }

    state.currentRoute = validRoute;

    if (updateHash && window.location.hash !== `#${validRoute}`) {
      window.location.hash = `#${validRoute}`;
    }

    document.querySelectorAll('.spa-page').forEach((sec) => {
      sec.classList.toggle('hidden', sec.id !== `page-${validRoute}`);
    });

    document.querySelectorAll('.nav-item, .mobile-nav-item').forEach((link) => {
      const isActive = link.dataset.route === validRoute;
      link.classList.toggle('active', isActive);
      if (isActive) {
        link.setAttribute('aria-current', 'page');
      } else {
        link.removeAttribute('aria-current');
      }
    });

    const mobileTitle = document.getElementById('mobile-page-title');
    if (mobileTitle) mobileTitle.textContent = ROUTE_TITLES[validRoute];

    updateTopbarContextUI();
    closeMobileSidebar();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function updateTopbarContextUI() {
    const route = state.currentRoute;
    const modeWrap = document.getElementById('topbar-mode-wrap');
    if (modeWrap) {
      // Di halaman Penerjemah sudah ada segmented control utama [BISINDO | SIBI]
      modeWrap.classList.toggle('hidden', route === 'penerjemah');
      modeWrap.classList.toggle('inline-flex', route !== 'penerjemah');
    }

    const camCta = document.getElementById('topbar-camera-cta');
    if (camCta) {
      // Sembunyikan duplikasi tombol Buka Kamera di Beranda, Penerjemah, dan Riwayat kosong
      const hideCta =
        route === 'beranda' ||
        route === 'penerjemah' ||
        (route === 'riwayat' && state.history.length === 0);
      camCta.classList.toggle('hidden', hideCta);
      camCta.classList.toggle('sm:inline-flex', !hideCta);
    }
  }

  function syncRangeProgress(input) {
    if (!input) return;
    const min = parseFloat(input.min || '0');
    const max = parseFloat(input.max || '100');
    const val = parseFloat(input.value || String(min));
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    input.style.setProperty('--range-progress', `${Math.max(0, Math.min(100, pct))}%`);
  }

  function setSettingsSaveBadge(mode = 'synced') {
    const badge = document.getElementById('settings-save-status');
    if (!badge) return;
    if (mode === 'dirty') {
      badge.className = 'inline-flex w-fit items-center gap-1.5 rounded-full bg-[#F4F3E8] px-3 py-1 text-xs font-semibold text-[#2D7A76]';
      badge.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-[#2D7A76]"></span><span>Belum disimpan</span>';
    } else if (mode === 'saved') {
      badge.className = 'inline-flex w-fit items-center gap-1.5 rounded-full bg-[#ECF5F4] px-3 py-1 text-xs font-semibold text-[#2D7A76]';
      badge.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-[#10B981]"></span><span>Tersimpan</span>';
    } else {
      badge.className = 'inline-flex w-fit items-center gap-1.5 rounded-full bg-[#ECF5F4] px-3 py-1 text-xs font-semibold text-[#2D7A76]';
      badge.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-[#10B981]"></span><span>Tersimpan otomatis</span>';
    }
  }

  // --------------------------------------------------------------------------
  // Autentikasi Mode Admin (RBAC: Pengguna vs Admin)
  // --------------------------------------------------------------------------
  function applyAdminRoleUI() {
    const isAdmin = Boolean(state.isAdmin);

    document.getElementById('sidebar-admin-section')?.classList.toggle('hidden', !isAdmin);
    document.getElementById('btn-open-admin-login')?.classList.toggle('hidden', isAdmin);

    const activeBar = document.getElementById('admin-active-bar');
    if (activeBar) {
      activeBar.classList.toggle('hidden', !isAdmin);
      activeBar.classList.toggle('flex', isAdmin);
    }
    const adminNameEl = document.getElementById('admin-username-label');
    if (adminNameEl) adminNameEl.textContent = state.adminUsername || 'admin';

    // Konfigurasi teknis server pada Pengaturan hanya untuk Admin
    document.getElementById('admin-server-config-fields')?.classList.toggle('hidden', !isAdmin);

    // Tombol Unggah Foto/Video di modal Kamus hanya untuk Admin
    const modalUploadBtn = document.getElementById('modal-dict-upload-btn');
    if (modalUploadBtn) {
      modalUploadBtn.classList.toggle('hidden', !isAdmin);
      modalUploadBtn.classList.toggle('inline-flex', isAdmin);
    }

    // Jika sedang di halaman dataset namun bukan admin lagi, keluarkan dengan aman
    if (!isAdmin && state.currentRoute === 'dataset') {
      if (state.datasetCamActive) stopDatasetCamera();
      navigateTo('beranda');
    }

    // Render ulang kartu Kamus agar ikon upload muncul/hilang sesuai hak akses
    renderDictionary();
  }

  function setPasswordVisibility(inputId, visible) {
    const input = document.getElementById(inputId);
    if (!input) return;
    input.type = visible ? 'text' : 'password';
    const toggleBtn = document.querySelector(`[data-toggle-password="${inputId}"]`);
    if (toggleBtn) {
      toggleBtn.setAttribute('aria-pressed', visible ? 'true' : 'false');
      toggleBtn.setAttribute('aria-label', visible ? 'Sembunyikan password' : 'Tampilkan password');
      toggleBtn.innerHTML = `<i data-lucide="${visible ? 'eye-off' : 'eye'}" class="h-[18px] w-[18px]"></i>`;
      if (window.lucide) window.lucide.createIcons({ nodes: [toggleBtn] });
    }
  }

  function openAdminLoginModal(noticeMessage = '') {
    const modal = document.getElementById('admin-login-modal');
    const errEl = document.getElementById('admin-login-error');
    const userInput = document.getElementById('admin-login-username');
    const passInput = document.getElementById('admin-login-password');
    if (errEl) {
      if (noticeMessage) {
        errEl.textContent = noticeMessage;
        errEl.classList.remove('hidden');
      } else {
        errEl.textContent = '';
        errEl.classList.add('hidden');
      }
    }
    if (passInput) passInput.value = '';
    setPasswordVisibility('admin-login-password', false);
    modal?.classList.remove('hidden');
    modal?.classList.add('flex');
    if (userInput) {
      if (!userInput.value) userInput.value = 'admin';
      setTimeout(() => passInput?.focus(), 40);
    }
  }

  function closeAdminLoginModal() {
    const modal = document.getElementById('admin-login-modal');
    modal?.classList.add('hidden');
    modal?.classList.remove('flex');
    setPasswordVisibility('admin-login-password', false);
    state.pendingAdminRoute = null;
  }

  async function checkAdminSession() {
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/auth/me`, {
        cache: 'no-store',
        credentials: 'include',
      });
      if (!res.ok) throw new Error('auth check failed');
      const data = await res.json();
      state.isAdmin = Boolean(data.is_admin);
      state.adminUsername = data.username || null;
    } catch {
      state.isAdmin = false;
      state.adminUsername = null;
    }
    applyAdminRoleUI();
    if (state.isAdmin) {
      await fetchDatasetFolders();
    }
  }

  async function handleAdminLoginSubmit(event) {
    event.preventDefault();
    const username = (document.getElementById('admin-login-username')?.value || '').trim();
    const password = document.getElementById('admin-login-password')?.value || '';
    const errEl = document.getElementById('admin-login-error');
    const submitBtn = document.getElementById('admin-login-submit');

    errEl?.classList.add('hidden');
    submitBtn?.setAttribute('disabled', 'true');

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ username, password }),
      });
      const contentType = res.headers.get('content-type') || '';
      const isJson = contentType.includes('application/json');
      const data = isJson ? await res.json().catch(() => ({})) : {};
      if (res.status === 404 || res.status === 405 || !isJson) {
        throw new Error(
          'Mode Admin (Perekam Dataset & Kelola Media) hanya tersedia pada server Python lokal. Penerjemah Isyarat, Kamus, Riwayat, dan Suara tetap aktif langsung di browser.'
        );
      }
      if (!res.ok) {
        throw new Error(data.detail || 'Username atau password Admin salah.');
      }

      state.isAdmin = true;
      state.adminUsername = data.username || username;
      const nextRoute = state.pendingAdminRoute;
      closeAdminLoginModal();
      applyAdminRoleUI();
      await fetchDatasetFolders();
      showToast(`Berhasil masuk sebagai Admin (${state.adminUsername}).`, 'success');
      if (nextRoute) {
        navigateTo(nextRoute);
      }
    } catch (err) {
      if (errEl) {
        errEl.textContent = err?.message || 'Login Admin gagal.';
        errEl.classList.remove('hidden');
      }
    } finally {
      submitBtn?.removeAttribute('disabled');
    }
  }

  async function handleAdminLogout() {
    try {
      await fetch(`${getApiBaseUrl()}/api/auth/logout`, {
        method: 'POST',
        credentials: 'include',
      });
    } catch {
      // Abaikan jika backend sedang offline
    }
    if (state.datasetCamActive) stopDatasetCamera();
    state.isAdmin = false;
    state.adminUsername = null;
    applyAdminRoleUI();
    showToast('Anda telah keluar dari Mode Admin (kembali ke Mode Pengguna).', 'info');
  }

  async function handleAdminChangePassword(event) {
    event.preventDefault();
    const curInput = document.getElementById('admin-current-password');
    const newInput = document.getElementById('admin-new-password');
    const current_password = curInput?.value || '';
    const new_password = newInput?.value || '';

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/auth/change-password`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ current_password, new_password }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Gagal mengubah password Admin.');
      if (curInput) curInput.value = '';
      if (newInput) newInput.value = '';
      showToast(data.message || 'Password Admin berhasil diperbarui.', 'success');
    } catch (err) {
      showToast(err?.message || 'Gagal mengubah password Admin.', 'error');
    }
  }

  // --------------------------------------------------------------------------
  // Sinkronisasi Pengaturan & Profil
  // --------------------------------------------------------------------------
  function loadLocalSettings() {
    try {
      const raw = localStorage.getItem(STORAGE_KEYS.SETTINGS);
      if (raw) {
        const parsed = JSON.parse(raw);
        state.settings = { ...DEFAULT_SETTINGS, ...parsed };
      }
    } catch {
      state.settings = { ...DEFAULT_SETTINGS };
    }
    state.activeMode = state.settings.default_mode === 'SIBI' ? 'SIBI' : 'BISINDO';
  }

  function saveLocalSettings() {
    try {
      localStorage.setItem(STORAGE_KEYS.SETTINGS, JSON.stringify(state.settings));
    } catch {
      // Abaikan jika kuota localStorage penuh
    }
  }

  async function syncSettingsFromBackend() {
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/settings`, { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      state.settings = { ...DEFAULT_SETTINGS, ...data };
      state.activeMode = state.settings.default_mode === 'SIBI' ? 'SIBI' : 'BISINDO';
      saveLocalSettings();
      applySettingsToUI();
    } catch {
      // Gunakan pengaturan lokal jika backend sedang offline
    }
  }

  function applySettingsToUI() {
    const s = state.settings;
    const initials = getInitials(s.full_name);

    // Hero & Sidebar profil
    const heroName = document.getElementById('hero-user-name');
    if (heroName) heroName.textContent = s.full_name || 'Pengguna IsyaratKu';

    const sidebarName = document.getElementById('sidebar-user-name');
    if (sidebarName) sidebarName.textContent = s.full_name || 'Pengguna IsyaratKu';

    const sidebarRole = document.getElementById('sidebar-user-role');
    if (sidebarRole) sidebarRole.textContent = s.institution || 'Umum';

    const sidebarAvatar = document.getElementById('sidebar-avatar');
    if (sidebarAvatar) {
      sidebarAvatar.textContent = initials;
      sidebarAvatar.style.backgroundColor = s.avatar_color || '#2D7A76';
    }

    // Form Pengaturan
    const nameInput = document.getElementById('setting-full-name');
    const instInput = document.getElementById('setting-institution');
    const previewAvatar = document.getElementById('settings-avatar-preview');
    const voiceSelect = document.getElementById('setting-tts-voice');
    const rateInput = document.getElementById('setting-tts-rate');
    const rateVal = document.getElementById('setting-tts-rate-val');
    const pitchInput = document.getElementById('setting-tts-pitch');
    const pitchVal = document.getElementById('setting-tts-pitch-val');
    const autoSpeak = document.getElementById('setting-auto-speak');
    const backendUrl = document.getElementById('setting-backend-url');
    const modelPath = document.getElementById('setting-model-path');
    const confInput = document.getElementById('setting-confidence-threshold');
    const confVal = document.getElementById('setting-confidence-val');

    if (nameInput) nameInput.value = s.full_name || '';
    if (instInput) instInput.value = s.institution || '';
    if (previewAvatar) {
      previewAvatar.textContent = initials;
      previewAvatar.style.backgroundColor = s.avatar_color || '#2D7A76';
    }

    document.querySelectorAll('.avatar-swatch').forEach((btn) => {
      btn.classList.toggle('selected', btn.dataset.color === s.avatar_color);
    });

    if (voiceSelect && s.tts_voice) {
      const hasOption = Array.from(voiceSelect.options).some((opt) => opt.value === s.tts_voice);
      voiceSelect.value = hasOption ? s.tts_voice : '';
    }

    const rate = Number(s.tts_rate || 1.0);
    const pitch = Number(s.tts_pitch || 1.0);
    const confPct = Math.round(Number(s.confidence_threshold || 0.75) * 100);

    if (rateInput) {
      rateInput.value = String(rate);
      syncRangeProgress(rateInput);
    }
    if (rateVal) rateVal.textContent = `${rate.toFixed(1)}x`;
    if (pitchInput) {
      pitchInput.value = String(pitch);
      syncRangeProgress(pitchInput);
    }
    if (pitchVal) pitchVal.textContent = pitch.toFixed(1);
    if (autoSpeak) autoSpeak.checked = Boolean(s.auto_speak);
    if (backendUrl) backendUrl.value = s.backend_url || 'http://localhost:8000';
    if (modelPath) modelPath.value = s.model_path || 'models/isyarat_model.h5';
    if (confInput) {
      confInput.value = String(confPct);
      syncRangeProgress(confInput);
    }
    if (confVal) confVal.textContent = `${confPct}%`;

    updateModeUI();
  }

  function updateModeUI() {
    const mode = state.activeMode;
    document.querySelectorAll('.mode-toggle-btn').forEach((btn) => {
      const isSelected = btn.dataset.modeBtn === mode;
      btn.classList.toggle('bg-[#2D7A76]', isSelected);
      btn.classList.toggle('text-white', isSelected);
      btn.classList.toggle('text-[#4A5D60]', !isSelected);
    });

    const statMode = document.getElementById('stat-active-mode');
    if (statMode) statMode.textContent = mode;

    const mobilePill = document.getElementById('mobile-mode-pill');
    if (mobilePill) mobilePill.textContent = mode;

    const overlayMode = document.getElementById('camera-overlay-mode');
    if (overlayMode) overlayMode.textContent = mode;

    const resultBadge = document.getElementById('result-mode-badge');
    if (resultBadge) resultBadge.textContent = mode;
  }

  async function handleSaveSettings(event) {
    event.preventDefault();

    const selectedSwatch = document.querySelector('.avatar-swatch.selected');
    const nextSettings = {
      full_name: (document.getElementById('setting-full-name')?.value || '').trim() || 'Pengguna IsyaratKu',
      institution: (document.getElementById('setting-institution')?.value || '').trim() || 'Umum',
      avatar_color: selectedSwatch?.dataset.color || state.settings.avatar_color || '#2D7A76',
      default_mode: state.activeMode,
      tts_voice: document.getElementById('setting-tts-voice')?.value || '',
      tts_rate: parseFloat(document.getElementById('setting-tts-rate')?.value || '1.0'),
      tts_pitch: parseFloat(document.getElementById('setting-tts-pitch')?.value || '1.0'),
      auto_speak: Boolean(document.getElementById('setting-auto-speak')?.checked),
      backend_url: (document.getElementById('setting-backend-url')?.value || '').trim() || 'http://localhost:8000',
      model_path: (document.getElementById('setting-model-path')?.value || '').trim() || 'models/isyarat_model.h5',
      confidence_threshold: parseInt(document.getElementById('setting-confidence-threshold')?.value || '75', 10) / 100,
    };

    state.settings = { ...state.settings, ...nextSettings };
    saveLocalSettings();
    applySettingsToUI();

    if (state.browserAiMode && !state.backendOnline) {
      setSettingsSaveBadge('saved');
      showToast('Pengaturan berhasil disimpan.', 'success');
      return;
    }

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/settings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify(nextSettings),
      });
      if (!res.ok) throw new Error('Gagal menyimpan ke server');
      const saved = await res.json();
      state.settings = { ...state.settings, ...saved };
      saveLocalSettings();
      applySettingsToUI();
      setSettingsSaveBadge('saved');
      showToast('Pengaturan berhasil disimpan dan disinkronkan.', 'success');
      await checkBackendHealth();
    } catch {
      setSettingsSaveBadge('saved');
      showToast('Pengaturan berhasil disimpan di perangkat ini.', 'success');
    }
  }

  // --------------------------------------------------------------------------
  // Status Kesehatan Backend & Model CV
  // --------------------------------------------------------------------------
  async function checkBackendHealth() {
    const prevKey = `${state.backendOnline}:${state.browserAiMode}:${state.modelLoaded}:${state.modelLabels.size}`;
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/health`, { cache: 'no-store' });
      if (!res.ok) throw new Error('HTTP error');
      const data = await res.json();
      state.backendOnline = data.status === 'online';
      state.browserAiMode = false;
      state.modelLoaded = Boolean(data.model_loaded);
      state.modelFile = data.model_file || null;
      state.modelLabels = new Set(
        Array.isArray(data.labels) ? data.labels.map((l) => String(l).trim().toLowerCase()) : []
      );
      state.mediapipeReady = Boolean(data.mediapipe_ready);
    } catch {
      state.backendOnline = false;
      // Fallback otomatis ke AI Browser (MediaPipe Web + MLP web_model.json) saat backend Python tidak ada (mis. Vercel)
      if (window.IsyaratWebAI) {
        try {
          const info = await window.IsyaratWebAI.loadModel();
          state.browserAiMode = true;
          state.modelLoaded = Boolean(info && info.loaded);
          state.modelFile = 'static/models/web_model.json (AI Browser)';
          state.modelLabels = new Set(
            Array.isArray(info?.labels) ? info.labels.map((l) => String(l).trim().toLowerCase()) : []
          );
          state.mediapipeReady = true;
        } catch {
          state.browserAiMode = false;
          state.modelLoaded = false;
          state.modelFile = null;
          state.modelLabels = new Set();
          state.mediapipeReady = false;
        }
      } else {
        state.browserAiMode = false;
        state.modelLoaded = false;
        state.modelFile = null;
        state.modelLabels = new Set();
        state.mediapipeReady = false;
      }
    }

    renderSystemStatusUI();
    const nextKey = `${state.backendOnline}:${state.browserAiMode}:${state.modelLoaded}:${state.modelLabels.size}`;
    if (nextKey !== prevKey) {
      renderDictionary();
    }
  }

  function renderSystemStatusUI() {
    // Sidebar Backend Status
    const sbBackend = document.getElementById('sidebar-backend-status');
    if (sbBackend) {
      if (state.backendOnline) {
        sbBackend.className = 'inline-flex items-center gap-1.5 font-semibold text-[#2D7A76]';
        sbBackend.innerHTML = '<span class="status-dot-pulse h-1.5 w-1.5 rounded-full bg-[#10B981]"></span>Terhubung';
      } else if (state.browserAiMode) {
        sbBackend.className = 'inline-flex items-center gap-1.5 font-semibold text-[#2D7A76]';
        sbBackend.innerHTML = '<span class="status-dot-pulse h-1.5 w-1.5 rounded-full bg-[#10B981]"></span>AI Browser';
      } else {
        sbBackend.className = 'inline-flex items-center gap-1.5 font-semibold text-[#B84562]';
        sbBackend.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-[#B84562]"></span>Offline';
      }
    }

    // Sidebar Model Status
    const sbModel = document.getElementById('sidebar-model-status');
    if (sbModel) {
      if (state.modelLoaded) {
        sbModel.className = 'inline-flex items-center gap-1.5 font-semibold text-[#2D7A76]';
        sbModel.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-[#10B981]"></span>Siap';
      } else {
        sbModel.className = 'inline-flex items-center gap-1.5 font-semibold text-amber-600';
        sbModel.innerHTML = '<span class="h-1.5 w-1.5 rounded-full bg-amber-500"></span>Belum Dimuat';
      }
    }

    // Beranda Stat Model Card (Copy ramah pengguna, tanpa path teknis)
    const statModel = document.getElementById('stat-model-status');
    const statModelSub = document.getElementById('stat-model-subtext');
    const statModelIcon = document.getElementById('stat-model-icon-wrap');
    if (statModel && statModelSub && statModelIcon) {
      if (!state.backendOnline && !state.browserAiMode) {
        statModel.textContent = 'Server Offline';
        statModel.className = 'font-heading mt-2.5 text-lg font-bold text-[#B84562]';
        statModelSub.textContent = 'Menunggu koneksi server lokal';
        statModelIcon.className = 'flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-[#FBF1F1] text-[#B84562]';
      } else if (state.modelLoaded) {
        statModel.textContent = 'Siap digunakan';
        statModel.className = 'font-heading mt-2.5 text-lg font-bold text-[#2D7A76]';
        statModelSub.textContent = state.browserAiMode
          ? 'Deteksi AI berjalan langsung di browser'
          : 'Deteksi isyarat real-time aktif';
        statModelIcon.className = 'flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-[#ECF5F4] text-[#2D7A76]';
      } else {
        statModel.textContent = 'Belum Dimuat';
        statModel.className = 'font-heading mt-2.5 text-lg font-bold text-amber-600';
        statModelSub.textContent = 'Model klasifikasi belum tersedia';
        statModelIcon.className = 'flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] bg-amber-50 text-amber-600';
      }
    }

    // Diagnostik Teknis pada Halaman Penerjemah (Path lengkap break-all tanpa terpotong)
    const diagModel = document.getElementById('diag-model');
    if (diagModel) {
      if (state.modelLoaded) {
        diagModel.textContent = state.modelFile || 'Model Siap';
        diagModel.className = 'font-mono-tabular mt-1 break-all text-xs font-semibold text-[#2D7A76]';
      } else {
        diagModel.textContent = 'Belum Dimuat (models/)';
        diagModel.className = 'font-mono-tabular mt-1 break-all text-xs font-semibold text-amber-600';
      }
    }

    const diagMp = document.getElementById('diag-mediapipe');
    if (diagMp) {
      if (!state.backendOnline && !state.browserAiMode) {
        diagMp.textContent = 'Server Offline';
        diagMp.className = 'font-mono-tabular mt-1 text-xs font-semibold text-[#B84562]';
      } else if (state.browserAiMode && state.browserAiLoading) {
        diagMp.textContent = 'Memuat MediaPipe Web...';
        diagMp.className = 'font-mono-tabular mt-1 text-xs font-semibold text-amber-600';
      } else if (state.mediapipeReady) {
        diagMp.textContent = state.browserAiMode ? 'Siap (MediaPipe Web)' : 'Siap (21 Landmark)';
        diagMp.className = 'font-mono-tabular mt-1 text-xs font-semibold text-[#2D7A76]';
      } else {
        diagMp.textContent = 'Tidak Tersedia';
        diagMp.className = 'font-mono-tabular mt-1 text-xs font-semibold text-amber-600';
      }
    }

    // Ringkasan Pill pada Header Accordion Diagnostik
    const pillModel = document.getElementById('diag-pill-model');
    if (pillModel) {
      if (state.modelLoaded) {
        pillModel.textContent = state.browserAiMode ? 'Model Web Siap' : 'Model Siap';
        pillModel.className = 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2.5 py-0.5 text-[11px] font-medium text-[#2D7A76]';
      } else {
        pillModel.textContent = 'Model Belum Dimuat';
        pillModel.className = 'font-mono-tabular rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700';
      }
    }

    const pillMp = document.getElementById('diag-pill-mp');
    if (pillMp) {
      if (!state.backendOnline && !state.browserAiMode) {
        pillMp.textContent = 'Landmark: Offline';
        pillMp.className = 'font-mono-tabular rounded-full bg-[#FBF1F1] px-2.5 py-0.5 text-[11px] font-medium text-[#B84562]';
      } else if (state.mediapipeReady) {
        pillMp.textContent = '21 Landmark';
        pillMp.className = 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2.5 py-0.5 text-[11px] font-medium text-[#2D7A76]';
      } else {
        pillMp.textContent = 'Sensor Nonaktif';
        pillMp.className = 'font-mono-tabular rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700';
      }
    }

    updateTranslatorBanners();
  }

  function updateTranslatorBanners() {
    const waitingBanner = document.getElementById('model-waiting-banner');
    const overlayDot = document.getElementById('camera-overlay-dot');
    const overlayText = document.getElementById('camera-overlay-text');
    const diagCam = document.getElementById('diag-camera');
    const diagWs = document.getElementById('diag-ws');
    const pillCam = document.getElementById('diag-pill-camera');
    const pillWs = document.getElementById('diag-pill-ws');

    if (waitingBanner) {
      // Tampilkan banner status eksplisit saat kamera aktif tetapi backend offline dan AI browser juga belum siap
      waitingBanner.classList.toggle('hidden', !(state.cameraActive && !state.modelLoaded));
      const waitMsg = document.getElementById('model-waiting-message');
      if (waitMsg) {
        if (!state.backendOnline && !state.browserAiMode) {
          waitMsg.innerHTML =
            '<span class="font-semibold text-amber-950">Model AI gagal dimuat:</span> Pastikan koneksi internet stabil agar file model <code>web_model.json</code> dapat dimuat di browser.';
        } else {
          waitMsg.innerHTML =
            '<span class="font-semibold text-amber-950">Model belum dimuat:</span> Kamera aktif — menunggu file model di folder <code>models/</code>.';
        }
      }
    }

    if (diagCam) {
      diagCam.textContent = state.cameraActive ? 'Aktif' : 'Nonaktif';
      diagCam.className = state.cameraActive
        ? 'font-mono-tabular mt-1 text-xs font-semibold text-[#2D7A76]'
        : 'font-mono-tabular mt-1 text-xs font-semibold text-[#4A5D60]';
    }

    if (pillCam) {
      pillCam.textContent = state.cameraActive ? 'Kamera: Aktif' : 'Kamera: Nonaktif';
      pillCam.className = state.cameraActive
        ? 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2.5 py-0.5 text-[11px] font-medium text-[#2D7A76]'
        : 'font-mono-tabular rounded-full border border-[#A7BCBD]/40 bg-[#F4F3E8] px-2.5 py-0.5 text-[11px] font-medium text-[#4A5D60]';
    }

    if (diagWs) {
      if (state.wsConnected) {
        diagWs.textContent = 'WebSocket Terhubung';
        diagWs.className = 'font-mono-tabular mt-1 text-xs font-semibold text-[#2D7A76]';
      } else if (state.backendOnline) {
        diagWs.textContent = state.cameraActive ? 'Menghubungkan WS...' : 'API Online (Standby)';
        diagWs.className = 'font-mono-tabular mt-1 text-xs font-semibold text-[#2D7A76]';
      } else if (state.browserAiMode) {
        diagWs.textContent = state.browserAiLoading
          ? 'Memuat MediaPipe Web...'
          : 'AI Browser (On-Device)';
        diagWs.className = 'font-mono-tabular mt-1 text-xs font-semibold text-[#2D7A76]';
      } else {
        diagWs.textContent = 'Terputus (Offline)';
        diagWs.className = 'font-mono-tabular mt-1 text-xs font-semibold text-[#B84562]';
      }
    }

    if (pillWs) {
      if (state.wsConnected) {
        pillWs.textContent = 'WS Terhubung';
        pillWs.className = 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2.5 py-0.5 text-[11px] font-medium text-[#2D7A76]';
      } else if (state.backendOnline) {
        pillWs.textContent = 'API Online';
        pillWs.className = 'font-mono-tabular rounded-full bg-[#F4F3E8] px-2.5 py-0.5 text-[11px] font-medium text-[#2D7A76]';
      } else if (state.browserAiMode) {
        pillWs.textContent = 'AI Browser';
        pillWs.className = 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2.5 py-0.5 text-[11px] font-medium text-[#2D7A76]';
      } else {
        pillWs.textContent = 'API Offline';
        pillWs.className = 'font-mono-tabular rounded-full bg-[#FBF1F1] px-2.5 py-0.5 text-[11px] font-medium text-[#B84562]';
      }
    }

    if (overlayDot && overlayText) {
      if (!state.cameraActive) {
        overlayDot.className = 'h-2 w-2 rounded-full bg-[#94A3B8]';
        overlayText.textContent = 'Kamera Nonaktif';
      } else if (state.browserAiMode && state.browserAiLoading) {
        overlayDot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-amber-500';
        overlayText.textContent = 'Memuat AI Browser...';
      } else if (!state.modelLoaded) {
        overlayDot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-amber-500';
        overlayText.textContent = 'Kamera Aktif — Menunggu Model';
      } else if (state.browserAiMode) {
        overlayDot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-[#10B981]';
        overlayText.textContent = 'Kamera Aktif (AI Browser)';
      } else {
        overlayDot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-[#10B981]';
        overlayText.textContent = 'Kamera Aktif';
      }
    }
  }

  // --------------------------------------------------------------------------
  // Webcam & WebSocket Real-Time (ANTI-FAKE DETECTION)
  // --------------------------------------------------------------------------
  function isVirtualCameraLabel(label) {
    return /\bobs\b|virtual|snap camera|manycam|vcam|xsplit/i.test(String(label || ''));
  }

  async function populateCameraDevices(activeDeviceId = '') {
    const selects = [
      document.getElementById('camera-device-select'),
      document.getElementById('dataset-camera-select'),
    ].filter(Boolean);
    if (selects.length === 0 || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === 'videoinput');
      selects.forEach((select) => {
        const prevValue = activeDeviceId || select.value;
        select.innerHTML = '<option value="">Kamera Otomatis (Asli)</option>';
        videoInputs.forEach((dev, idx) => {
          const opt = document.createElement('option');
          opt.value = dev.deviceId;
          opt.textContent = dev.label || `Webcam ${idx + 1}`;
          select.appendChild(opt);
        });
        if (prevValue && Array.from(select.options).some((o) => o.value === prevValue)) {
          select.value = prevValue;
        }
      });
    } catch {
      // Abaikan jika browser belum mengizinkan enumerasi perangkat
    }
  }

  async function safePlayVideo(video) {
    if (!video) return;
    // Pastikan atribut wajib autoplay mobile (Android Chrome & iOS Safari) aktif
    video.muted = true;
    video.playsInline = true;
    try {
      await video.play();
    } catch (err) {
      // Pada Chrome Android, atribut autoplay + pemanggilan video.play() berdekatan
      // dapat memicu AbortError yang tidak berbahaya saat stream sebenarnya sudah berjalan.
      if (err?.name === 'AbortError') {
        await new Promise((resolve) => setTimeout(resolve, 120));
        if (video.srcObject && video.paused) {
          try {
            await video.play();
          } catch (retryErr) {
            if (retryErr?.name !== 'AbortError') throw retryErr;
          }
        }
        return;
      }
      throw err;
    }
  }

  async function requestCameraStream(selectedDeviceId) {
    const attempts = [];
    if (selectedDeviceId) {
      attempts.push({ deviceId: { exact: selectedDeviceId }, width: { ideal: 640 }, height: { ideal: 480 } });
      attempts.push({ deviceId: { exact: selectedDeviceId } });
    } else {
      // Jika pengguna memilih otomatis, hindari kamera virtual (OBS) dan prioritaskan Integrated/webcam fisik
      if (navigator.mediaDevices.enumerateDevices) {
        try {
          const devices = await navigator.mediaDevices.enumerateDevices();
          const physicalCams = devices
            .filter((d) => d.kind === 'videoinput' && d.deviceId && d.label && !isVirtualCameraLabel(d.label))
            .sort((a, b) => {
              const aPref = /integrated|built-in|laptop|front|hd\s*camera/i.test(a.label) ? 0 : 1;
              const bPref = /integrated|built-in|laptop|front|hd\s*camera/i.test(b.label) ? 0 : 1;
              return aPref - bPref;
            });
          physicalCams.forEach((cam) => {
            attempts.push({ deviceId: { exact: cam.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } });
            attempts.push({ deviceId: { exact: cam.deviceId } });
          });
        } catch {
          // Lanjut ke fallback standar
        }
      }
      // Prioritaskan kamera depan (selfie) pada HP, lalu fallback kompatibel untuk semua webcam
      attempts.push({ facingMode: { ideal: 'user' }, width: { ideal: 640 }, height: { ideal: 480 } });
      attempts.push({ width: { ideal: 640 }, height: { ideal: 480 } });
      attempts.push(true);
    }

    let lastError = null;
    for (const videoConstraint of attempts) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
        // Jika izin baru diberikan dan stream pertama jatuh ke kamera virtual (OBS),
        // coba buka webcam fisik DULU baru hentikan stream virtual bila berhasil.
        if (!selectedDeviceId && navigator.mediaDevices.enumerateDevices) {
          const track = stream.getVideoTracks()[0];
          if (track && isVirtualCameraLabel(track.label)) {
            try {
              const devices = await navigator.mediaDevices.enumerateDevices();
              const physicalCams = devices
                .filter((d) => d.kind === 'videoinput' && d.deviceId && !isVirtualCameraLabel(d.label))
                .sort((a, b) => {
                  const aPref = /integrated|built-in|laptop|front|hd\s*camera/i.test(a.label) ? 0 : 1;
                  const bPref = /integrated|built-in|laptop|front|hd\s*camera/i.test(b.label) ? 0 : 1;
                  return aPref - bPref;
                });
              for (const cam of physicalCams) {
                try {
                  const realStream = await navigator.mediaDevices.getUserMedia({
                    video: { deviceId: { exact: cam.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } },
                    audio: false,
                  });
                  stream.getTracks().forEach((t) => t.stop());
                  return realStream;
                } catch {
                  // Coba kamera fisik berikutnya
                }
              }
            } catch {
              // Pertahankan stream yang sudah aktif
            }
          }
        }
        return stream;
      } catch (err) {
        lastError = err;
        if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
          throw err;
        }
      }
    }

    // Jika masih NotReadableError dan pengguna tidak mengunci 1 perangkat, coba perangkat kamera lain
    if (!selectedDeviceId && navigator.mediaDevices.enumerateDevices) {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = devices.filter((d) => d.kind === 'videoinput' && d.deviceId);
        for (const dev of videoInputs) {
          try {
            return await navigator.mediaDevices.getUserMedia({
              video: { deviceId: { exact: dev.deviceId } },
              audio: false,
            });
          } catch (err) {
            lastError = err;
          }
        }
      } catch {
        // Abaikan jika enumerasi gagal
      }
    }

    throw lastError;
  }

  async function startCamera() {
    if (state.cameraStarting) return;
    const errorBanner = document.getElementById('camera-error-banner');
    const errorMsg = document.getElementById('camera-error-message');
    errorBanner?.classList.add('hidden');

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const isInsecureOrigin =
        window.location.protocol !== 'https:' &&
        window.location.hostname !== 'localhost' &&
        window.location.hostname !== '127.0.0.1';
      if (errorMsg) {
        errorMsg.textContent = isInsecureOrigin
          ? `Browser memblokir kamera pada alamat ${window.location.origin}. Buka aplikasi melalui HTTPS atau http://localhost:8000.`
          : 'Browser ini tidak mendukung akses webcam (getUserMedia). Gunakan Chrome/Edge versi terbaru.';
      }
      errorBanner?.classList.remove('hidden');
      showToast('Browser memblokir atau tidak mendukung akses kamera.', 'error');
      return;
    }

    if (state.datasetCamActive) {
      stopDatasetCamera();
    }

    state.cameraStarting = true;
    const startBtnEl = document.getElementById('btn-start-camera');
    startBtnEl?.setAttribute('disabled', 'true');

    try {
      // Hentikan stream lama terlebih dahulu bila masih tersisa agar tidak bentrok
      if (state.mediaStream) {
        state.mediaStream.getTracks().forEach((track) => track.stop());
        state.mediaStream = null;
      }

      const selectedDeviceId = document.getElementById('camera-device-select')?.value || '';
      const stream = await requestCameraStream(selectedDeviceId);

      state.mediaStream = stream;
      state.cameraActive = true;

      const video = document.getElementById('webcam-video');
      if (video) {
        video.srcObject = stream;
        video.classList.remove('hidden');
        await safePlayVideo(video);
      }
      document.getElementById('landmark-overlay-canvas')?.classList.remove('hidden');

      // Perbarui daftar label kamera setelah izin diberikan browser
      await populateCameraDevices();

      document.getElementById('camera-stage-wrap')?.classList.add('is-live');
      document.getElementById('camera-placeholder')?.classList.add('hidden');
      document.getElementById('camera-scanner')?.classList.remove('hidden');
      const startBtn = document.getElementById('btn-start-camera');
      const stopBtn = document.getElementById('btn-stop-camera');
      if (startBtn) {
        startBtn.setAttribute('disabled', 'true');
        startBtn.classList.add('hidden');
      }
      if (stopBtn) {
        stopBtn.removeAttribute('disabled');
        stopBtn.classList.remove('hidden');
        stopBtn.classList.add('inline-flex');
      }

      await checkBackendHealth();
      if (state.backendOnline) {
        connectWebSocket();
        updateTranslatorBanners();
        if (state.modelLoaded) {
          showToast('Kamera aktif. Deteksi real-time dimulai.', 'success');
        } else {
          showToast('Kamera aktif. Menunggu integrasi model CV pada backend Python.', 'warning');
        }
      } else if (state.browserAiMode && window.IsyaratWebAI) {
        updateTranslatorBanners();
        startBrowserAiLoop();
      } else {
        updateTranslatorBanners();
        showToast('Kamera aktif, namun model AI belum berhasil dimuat.', 'warning');
      }
    } catch (err) {
      state.cameraActive = false;
      startBtnEl?.removeAttribute('disabled');
      let reason = `Tidak dapat mengakses kamera (${err?.name || 'Error'}: ${err?.message || 'Kesalahan tidak diketahui'}).`;
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        reason = 'Izin akses kamera ditolak. Klik ikon gembok/kamera di sebelah kiri alamat URL browser lalu pilih "Izinkan / Allow" untuk Kamera, kemudian coba lagi.';
      } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
        reason = 'Perangkat webcam tidak terdeteksi oleh browser. Pastikan kamera terpasang dan izin kamera aktif.';
      } else if (err?.name === 'NotReadableError' || err?.name === 'TrackStartError') {
        reason = 'Kamera sedang digunakan oleh aplikasi lain (misal Zoom, OBS, Camera, atau tab lain), atau kamera sedang sibuk. Tutup aplikasi lain lalu coba lagi.';
      }

      if (errorMsg) errorMsg.textContent = reason;
      errorBanner?.classList.remove('hidden');

      const diagCam = document.getElementById('diag-camera');
      if (diagCam) {
        diagCam.textContent = `Gagal (${err?.name || 'Error'})`;
        diagCam.className = 'mt-1 text-xs font-bold text-red-600';
      }
      showToast(`Gagal mengaktifkan kamera (${err?.name || 'Error'}).`, 'error');
    } finally {
      state.cameraStarting = false;
    }
  }

  function stopBrowserAiLoop() {
    if (state.browserAiTimer) {
      clearInterval(state.browserAiTimer);
      state.browserAiTimer = null;
    }
    state.browserAiBusy = false;
    state.browserAiLoading = false;
  }

  async function startBrowserAiLoop() {
    if (!state.cameraActive || !window.IsyaratWebAI) return;
    stopBrowserAiLoop();

    const wasReady = window.IsyaratWebAI.isLandmarkerReady();
    if (!wasReady) {
      state.browserAiLoading = true;
      renderSystemStatusUI();
      showToast('Memuat sensor tangan MediaPipe di browser (pertama kali ~5 detik)...', 'info');
    }

    try {
      await Promise.all([
        window.IsyaratWebAI.loadModel(),
        window.IsyaratWebAI.initHandLandmarker(),
      ]);
    } catch (err) {
      state.browserAiLoading = false;
      state.mediapipeReady = false;
      renderSystemStatusUI();
      showToast(
        `Gagal memuat MediaPipe Web (${err?.message || 'periksa koneksi internet'}).`,
        'error'
      );
      return;
    }

    if (!state.cameraActive) {
      state.browserAiLoading = false;
      return;
    }

    state.browserAiLoading = false;
    state.browserAiReady = true;
    state.mediapipeReady = true;
    renderSystemStatusUI();
    showToast('AI Browser siap! Arahkan tangan ke kamera untuk menerjemahkan.', 'success');

    const video = document.getElementById('webcam-video');
    state.browserAiTimer = setInterval(() => {
      if (!state.cameraActive || state.browserAiBusy || !video || video.readyState < 2) {
        return;
      }
      state.browserAiBusy = true;
      try {
        const threshold = Number(state.settings.confidence_threshold ?? 0.55);
        const payload = window.IsyaratWebAI.processVideoFrame(
          video,
          state.activeMode,
          threshold
        );
        if (payload) {
          handleWsMessage(payload);
        }
      } catch {
        // Lewati frame bila transisi video/orientation sedang berlangsung
      } finally {
        state.browserAiBusy = false;
      }
    }, 140);
  }

  function stopCamera() {
    stopBrowserAiLoop();
    if (state.frameTimer) {
      clearInterval(state.frameTimer);
      state.frameTimer = null;
    }

    if (state.ws) {
      try {
        state.ws.close();
      } catch {
        // Abaikan error saat penutupan
      }
      state.ws = null;
      state.wsConnected = false;
    }

    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((track) => track.stop());
      state.mediaStream = null;
    }

    state.cameraActive = false;
    state.wsInFlight = false;
    state.predictionBuffer = [];
    clearLandmarkOverlay();

    const video = document.getElementById('webcam-video');
    if (video) {
      video.pause();
      video.srcObject = null;
      video.classList.add('hidden');
    }
    document.getElementById('landmark-overlay-canvas')?.classList.add('hidden');

    document.getElementById('camera-stage-wrap')?.classList.remove('is-live');
    document.getElementById('camera-placeholder')?.classList.remove('hidden');
    document.getElementById('camera-scanner')?.classList.add('hidden');
    document.getElementById('live-prediction-overlay')?.classList.add('hidden');
    const startBtn = document.getElementById('btn-start-camera');
    const stopBtn = document.getElementById('btn-stop-camera');
    if (startBtn) {
      startBtn.removeAttribute('disabled');
      startBtn.classList.remove('hidden');
    }
    if (stopBtn) {
      stopBtn.setAttribute('disabled', 'true');
      stopBtn.classList.add('hidden');
      stopBtn.classList.remove('inline-flex');
    }

    updateTranslatorBanners();
    showToast('Kamera dimatikan.', 'info');
  }

  function connectWebSocket() {
    if (!state.cameraActive) return;

    if (state.ws) {
      try {
        state.ws.close();
      } catch {
        // Abaikan
      }
    }

    try {
      const ws = new WebSocket(getWsUrl());
      state.ws = ws;

      ws.onopen = () => {
        state.wsConnected = true;
        state.backendOnline = true;
        renderSystemStatusUI();
        startFrameStreaming();
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          handleWsMessage(data);
        } catch {
          // Abaikan payload non-JSON
        }
      };

      ws.onerror = () => {
        state.wsConnected = false;
        updateTranslatorBanners();
      };

      ws.onclose = () => {
        state.wsConnected = false;
        state.wsInFlight = false;
        clearLandmarkOverlay();
        if (state.frameTimer) {
          clearInterval(state.frameTimer);
          state.frameTimer = null;
        }
        updateTranslatorBanners();
      };
    } catch {
      state.wsConnected = false;
      updateTranslatorBanners();
    }
  }

  function clearLandmarkOverlay() {
    const overlay = document.getElementById('landmark-overlay-canvas');
    if (!overlay) return;
    const ctx = overlay.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  function drawHandLandmarks(hands, overlayId = 'landmark-overlay-canvas', videoId = 'webcam-video', forceShow = false) {
    const overlay = document.getElementById(overlayId);
    const video = document.getElementById(videoId);
    if (!overlay || !video) return;

    const rect = overlay.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (overlay.width !== cw || overlay.height !== ch) {
      overlay.width = cw;
      overlay.height = ch;
    }

    const ctx = overlay.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, cw, ch);

    if ((!forceShow && !state.showHandSensor) || !Array.isArray(hands) || hands.length === 0) {
      return;
    }

    // Hitung proyeksi object-cover agar titik sensor menempel persis di jari video
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.max(cw / vw, ch / vh);
    const drawnW = vw * scale;
    const drawnH = vh * scale;
    const offsetX = (cw - drawnW) * 0.5;
    const offsetY = (ch - drawnH) * 0.5;

    const toPx = (nx, ny) => [offsetX + nx * drawnW, offsetY + ny * drawnH];

    hands.forEach((landmarks, handIdx) => {
      if (!Array.isArray(landmarks) || landmarks.length < 21) return;
      const pts = landmarks.map(([nx, ny]) => toPx(nx, ny));

      // 1. Kotak sensor sudut (bounding box brackets)
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      pts.forEach(([x, y]) => {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      });
      const pad = 16;
      const bx1 = Math.max(4, minX - pad);
      const by1 = Math.max(4, minY - pad);
      const bx2 = Math.min(cw - 4, maxX + pad);
      const by2 = Math.min(ch - 4, maxY + pad);
      const corner = Math.min(20, (bx2 - bx1) * 0.28, (by2 - by1) * 0.28);

      ctx.save();
      ctx.strokeStyle = handIdx === 0 ? 'rgba(16, 185, 129, 0.92)' : 'rgba(139, 92, 246, 0.92)';
      ctx.lineWidth = 2.5;
      ctx.lineCap = 'round';
      ctx.beginPath();
      // Kiri atas
      ctx.moveTo(bx1, by1 + corner); ctx.lineTo(bx1, by1); ctx.lineTo(bx1 + corner, by1);
      // Kanan atas
      ctx.moveTo(bx2 - corner, by1); ctx.lineTo(bx2, by1); ctx.lineTo(bx2, by1 + corner);
      // Kiri bawah
      ctx.moveTo(bx1, by2 - corner); ctx.lineTo(bx1, by2); ctx.lineTo(bx1 + corner, by2);
      // Kanan bawah
      ctx.moveTo(bx2 - corner, by2); ctx.lineTo(bx2, by2); ctx.lineTo(bx2, by2 - corner);
      ctx.stroke();

      // 2. Garis rangka tulang tangan (21 koneksi MediaPipe — tanpa shadowBlur berat agar mulus)
      ctx.strokeStyle = handIdx === 0 ? '#38BDF8' : '#A78BFA';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      HAND_CONNECTIONS.forEach(([a, b]) => {
        const [ax, ay] = pts[a];
        const [bx, by] = pts[b];
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      });
      ctx.stroke();

      // 3. Titik 21 sendi jari (ujung jari hijau zamrud, sendi lain biru)
      pts.forEach(([x, y], idx) => {
        const isTip = FINGERTIP_INDICES.has(idx);
        ctx.beginPath();
        ctx.arc(x, y, isTip ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? '#E6748E' : '#2D7A76';
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = '#FFFFFF';
        ctx.stroke();
      });
      ctx.restore();
    });
  }

  function startFrameStreaming() {
    if (state.frameTimer) clearInterval(state.frameTimer);

    const video = document.getElementById('webcam-video');
    const canvas = document.getElementById('capture-canvas');
    if (!video || !canvas) return;
    const ctx = canvas.getContext('2d');

    // Kirim frame ~8 FPS dengan rasio aspek asli (tanpa distorsi) & anti-overlap guard
    state.frameTimer = setInterval(() => {
      if (
        !state.cameraActive ||
        !state.ws ||
        state.ws.readyState !== WebSocket.OPEN ||
        video.readyState < 2
      ) {
        return;
      }

      // Reset pengaman jika server butuh > 2 detik untuk membalas agar tidak pernah macet
      if (state.wsInFlight && Date.now() - state.wsLastSentAt < 2000) {
        return;
      }

      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const targetW = 320;
      const targetH = Math.max(180, Math.round((vh / vw) * targetW));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frameDataUrl = canvas.toDataURL('image/jpeg', 0.58);

      state.wsInFlight = true;
      state.wsLastSentAt = Date.now();
      state.ws.send(
        JSON.stringify({
          type: 'frame',
          frame: frameDataUrl,
          mode: state.activeMode,
          confidence_threshold: Number(state.settings.confidence_threshold || 0.5),
        })
      );
    }, 130);
  }

  function handleWsMessage(data) {
    if (data.type === 'result') {
      state.wsInFlight = false;
      drawHandLandmarks(data.landmarks || []);
    }

    if (typeof data.model_loaded === 'boolean') {
      state.modelLoaded = data.model_loaded;
    }
    if (typeof data.mediapipe_ready === 'boolean') {
      state.mediapipeReady = data.mediapipe_ready;
    }

    const diagMp = document.getElementById('diag-mediapipe');
    if (diagMp && state.cameraActive && data.type === 'result') {
      if (!state.mediapipeReady) {
        diagMp.textContent = 'Tidak Tersedia';
        diagMp.className = 'mt-1 text-xs font-bold text-amber-600';
      } else if (data.hands_detected) {
        diagMp.textContent = `Tangan Terdeteksi (${data.hand_count || 1})`;
        diagMp.className = 'mt-1 text-xs font-bold text-emerald-600';
      } else {
        diagMp.textContent = 'Menunggu Tangan';
        diagMp.className = 'mt-1 text-xs font-bold text-slate-600';
      }
    }

    const predOverlay = document.getElementById('live-prediction-overlay');

    // Jika model belum dimuat, pastikan tidak ada prediksi yang ditambahkan
    if (data.status === 'model_not_loaded' || !state.modelLoaded) {
      predOverlay?.classList.add('hidden');
      renderSystemStatusUI();
      return;
    }

    // Hanya memproses prediksi nyata dari model CV terlatih
    const prefixEl = document.getElementById('live-prediction-prefix');
    const labelEl = document.getElementById('live-prediction-label');
    const confEl = document.getElementById('live-prediction-conf');

    if (data.status === 'detected' && data.prediction) {
      const rawLabel = String(data.prediction).trim();
      const rawConf = Number(data.confidence || 0);
      const now = Date.now();

      // Temporal Smoothing: simpan maks 4 frame terbaru dalam 1.2 detik terakhir
      state.predictionBuffer.push({ label: rawLabel, conf: rawConf, ts: now });
      state.predictionBuffer = state.predictionBuffer
        .filter((entry) => now - entry.ts <= 1200)
        .slice(-4);

      // Hitung suara terbanyak (voting) di buffer untuk menstabilkan deteksi
      const tally = new Map();
      state.predictionBuffer.forEach((entry) => {
        const prev = tally.get(entry.label) || { count: 0, confSum: 0 };
        prev.count += 1;
        prev.confSum += entry.conf;
        tally.set(entry.label, prev);
      });

      let bestLabel = rawLabel;
      let bestCount = 0;
      let bestAvgConf = rawConf;
      tally.forEach((stats, lbl) => {
        if (stats.count > bestCount || (stats.count === bestCount && stats.confSum / stats.count > bestAvgConf)) {
          bestLabel = lbl;
          bestCount = stats.count;
          bestAvgConf = stats.confSum / stats.count;
        }
      });

      const confPct = Math.round(bestAvgConf * 100);
      const isStabilized = bestCount >= 2 || bestAvgConf >= 0.85;

      if (prefixEl) {
        prefixEl.textContent = isStabilized ? 'Terdeteksi:' : 'Menstabilkan:';
        prefixEl.className = isStabilized
          ? 'font-semibold text-[#2D7A76]'
          : 'font-semibold text-[#2D7A76]';
      }
      if (labelEl) labelEl.textContent = bestLabel;
      if (confEl) {
        confEl.textContent = `${confPct}%`;
        confEl.className = isStabilized
          ? 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2 py-0.5 text-[11px] font-semibold text-[#2D7A76]'
          : 'font-mono-tabular rounded-full bg-[#ECF5F4] px-2 py-0.5 text-[11px] font-semibold text-[#2D7A76]';
      }
      predOverlay?.classList.remove('hidden');

      // Hanya tambahkan ke teks bila pose sudah stabil (minimal 2 frame konsisten atau conf >= 85%)
      if (isStabilized && (bestLabel !== state.lastPredictedLabel || now - state.lastPredictedAt > 1500)) {
        state.lastPredictedLabel = bestLabel;
        state.lastPredictedAt = now;
        appendTranslationText(bestLabel);
        if (state.settings.auto_speak) {
          speakText(bestLabel);
        }
      }
    } else if (data.status === 'low_confidence' && data.top_prediction && data.hands_detected) {
      // Tampilkan umpan balik transparan saat tangan terdeteksi namun di bawah ambang batas
      const cand = String(data.top_prediction).trim();
      const confPct = Math.round(Number(data.confidence || 0) * 100);
      if (prefixEl) {
        prefixEl.textContent = 'Kandidat (di bawah batas):';
        prefixEl.className = 'font-semibold text-amber-700';
      }
      if (labelEl) labelEl.textContent = cand;
      if (confEl) {
        confEl.textContent = `${confPct}%`;
        confEl.className = 'font-mono-tabular rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-700';
      }
      predOverlay?.classList.remove('hidden');
    } else {
      state.predictionBuffer = [];
      predOverlay?.classList.add('hidden');
    }
  }

  function appendTranslationText(word) {
    const textarea = document.getElementById('translation-output');
    if (!textarea) return;
    const current = textarea.value.trim();
    textarea.value = current ? `${current} ${word}` : word;
    updateCharCount();
  }

  function updateCharCount() {
    const textarea = document.getElementById('translation-output');
    const counter = document.getElementById('translation-char-count');
    if (textarea && counter) {
      counter.textContent = `${textarea.value.length} karakter`;
    }
  }

  // --------------------------------------------------------------------------
  // Text-to-Speech (Web Speech API — Prioritas id-ID)
  // --------------------------------------------------------------------------
  function populateVoices() {
    if (!('speechSynthesis' in window)) {
      const status = document.getElementById('tts-status-indicator');
      if (status) status.textContent = 'TTS tidak didukung di browser ini';
      return;
    }

    const voices = window.speechSynthesis.getVoices() || [];
    // Urutkan agar suara Bahasa Indonesia (id-ID / id) tampil paling atas
    state.availableVoices = [...voices].sort((a, b) => {
      const aId = a.lang.toLowerCase().startsWith('id') ? 0 : 1;
      const bId = b.lang.toLowerCase().startsWith('id') ? 0 : 1;
      if (aId !== bId) return aId - bId;
      return a.name.localeCompare(b.name);
    });

    const select = document.getElementById('setting-tts-voice');
    if (!select) return;

    const currentSaved = state.settings.tts_voice || '';
    select.innerHTML = '<option value="">Otomatis (Prioritas Bahasa Indonesia)</option>';

    state.availableVoices.forEach((voice) => {
      const opt = document.createElement('option');
      opt.value = voice.name;
      const isIndo = voice.lang.toLowerCase().startsWith('id');
      opt.textContent = `${voice.name} (${voice.lang})${isIndo ? ' ★ Rekomendasi' : ''}`;
      select.appendChild(opt);
    });

    if (currentSaved && Array.from(select.options).some((o) => o.value === currentSaved)) {
      select.value = currentSaved;
    }
  }

  function resolveVoice() {
    if (!state.availableVoices.length && 'speechSynthesis' in window) {
      populateVoices();
    }
    if (state.settings.tts_voice) {
      const chosen = state.availableVoices.find((v) => v.name === state.settings.tts_voice);
      if (chosen) return chosen;
    }
    return (
      state.availableVoices.find((v) => v.lang.toLowerCase() === 'id-id') ||
      state.availableVoices.find((v) => v.lang.toLowerCase().startsWith('id')) ||
      null
    );
  }

  function speakText(text, customRate = null, customPitch = null) {
    const cleaned = String(text || '').trim();
    if (!cleaned) {
      showToast('Tidak ada teks untuk diucapkan.', 'warning');
      return;
    }

    if (!('speechSynthesis' in window)) {
      showToast('Browser Anda tidak mendukung fitur suara (Web Speech API).', 'error');
      return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(cleaned);
    utterance.lang = 'id-ID';
    utterance.rate = Number(customRate ?? state.settings.tts_rate ?? 1.0);
    utterance.pitch = Number(customPitch ?? state.settings.tts_pitch ?? 1.0);

    const voice = resolveVoice();
    if (voice) utterance.voice = voice;

    const statusEl = document.getElementById('tts-status-indicator');
    const speakLabel = document.getElementById('btn-speak-label');

    utterance.onstart = () => {
      state.isSpeaking = true;
      if (statusEl) statusEl.textContent = 'Sedang membacakan teks...';
      if (speakLabel) speakLabel.textContent = 'Hentikan Suara';
    };

    const resetSpeechState = () => {
      state.isSpeaking = false;
      if (statusEl) statusEl.textContent = 'Suara Indonesia siap';
      if (speakLabel) speakLabel.textContent = 'Ucapkan Suara';
    };

    utterance.onend = resetSpeechState;
    utterance.onerror = resetSpeechState;

    window.speechSynthesis.speak(utterance);
  }

  async function copyToClipboard(text) {
    const cleaned = String(text || '').trim();
    if (!cleaned) {
      showToast('Tidak ada teks untuk disalin.', 'warning');
      return;
    }
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(cleaned);
      } else {
        const temp = document.createElement('textarea');
        temp.value = cleaned;
        document.body.appendChild(temp);
        temp.select();
        document.execCommand('copy');
        temp.remove();
      }
      showToast('Teks berhasil disalin ke clipboard.', 'success');
    } catch {
      showToast('Gagal menyalin teks ke clipboard.', 'error');
    }
  }

  // --------------------------------------------------------------------------
  // Kamus Isyarat (Pencarian, Filter Real-Time, Indeks A-Z, & Modal Flashcard)
  // --------------------------------------------------------------------------
  function isItemSupportedByModel(item) {
    if (!item.aiLabel) return false;
    if (state.modelLabels.size === 0) return false;
    return state.modelLabels.has(item.aiLabel.toLowerCase());
  }

  function renderDictionaryAzBar() {
    const bar = document.getElementById('dictionary-az-bar');
    if (!bar || bar.childElementCount > 0) return;
    const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
    bar.innerHTML = letters
      .map(
        (ltr) => `
          <button
            type="button"
            data-jump-letter="${ltr}"
            class="flex h-11 w-11 shrink-0 items-center justify-center rounded-[10px] border border-[#A7BCBD]/40 bg-[#F9FAF7] font-heading text-sm font-bold text-[#4A5D60] transition hover:border-[#6BB1AD] hover:bg-[#2D7A76] hover:text-white sm:h-8 sm:w-8 sm:rounded-[8px] sm:text-xs"
            title="Buka panduan Huruf ${ltr}"
          >${ltr}</button>
        `
      )
      .join('');
  }

  function renderDictionary() {
    renderDictionaryAzBar();

    const grid = document.getElementById('dictionary-grid');
    const empty = document.getElementById('dictionary-empty');
    const countLabel = document.getElementById('dictionary-result-count');
    const statDict = document.getElementById('stat-total-dictionary');
    const statTotalHeader = document.getElementById('dict-stat-total');
    const statAiHeader = document.getElementById('dict-stat-ai-ready');

    const aiReadyCount = DICTIONARY_ITEMS.filter(isItemSupportedByModel).length;
    if (statDict) statDict.textContent = String(DICTIONARY_ITEMS.length);
    if (statTotalHeader) statTotalHeader.textContent = String(DICTIONARY_ITEMS.length);
    if (statAiHeader) statAiHeader.textContent = String(aiReadyCount);
    if (!grid) return;

    const q = state.dictQuery.trim().toLowerCase();
    const filter = state.dictFilter;

    const filtered = DICTIONARY_ITEMS.filter((item) => {
      const matchesFilter =
        filter === 'Semua' ||
        (filter === 'Aktif AI' ? isItemSupportedByModel(item) : item.system === filter || item.category === filter);

      const matchesQuery =
        !q ||
        item.word.toLowerCase().includes(q) ||
        (item.letterKey && item.letterKey.toLowerCase() === q) ||
        item.system.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q) ||
        (item.hands && item.hands.toLowerCase().includes(q)) ||
        item.shortDesc.toLowerCase().includes(q) ||
        item.steps.some((st) => st.toLowerCase().includes(q));

      return matchesFilter && matchesQuery;
    });

    state.dictFilteredIds = filtered.map((i) => i.id);

    if (countLabel) {
      countLabel.textContent = `Menampilkan ${filtered.length} dari ${DICTIONARY_ITEMS.length} kosakata`;
    }

    if (filtered.length === 0) {
      grid.innerHTML = '';
      empty?.classList.remove('hidden');
      return;
    }

    empty?.classList.add('hidden');
    grid.innerHTML = filtered
      .map((item) => {
        const aiReady = isItemSupportedByModel(item);
        const systemBadgeClass =
          item.system === 'BISINDO'
            ? 'bg-[#ECF5F4] text-[#2D7A76]'
            : 'bg-[#FBF1F1] text-[#B84562]';

        return `
          <article
            data-dict-id="${escapeHtml(item.id)}"
            class="dict-card group flex cursor-pointer flex-col overflow-hidden"
          >
            <!-- Media Thumbnail 4:3 Jernih (Tanpa Tumpukan Badge di Atas Foto) -->
            <div class="relative aspect-[4/3] w-full overflow-hidden bg-[#EEF2FA]">
              ${buildDictionaryVisual(item, false)}
            </div>

            <!-- Konten Kartu: Metadata Pastel + Judul + Aksi Audio (>= 44px touch target di mobile) -->
            <div class="flex flex-1 flex-col p-3.5 sm:p-4">
              <div class="mb-2 flex flex-wrap items-center gap-1.5">
                <span class="rounded-full px-2 py-0.5 text-[11px] font-semibold sm:text-[10px] ${systemBadgeClass}">
                  ${escapeHtml(item.system)}
                </span>
                ${
                  aiReady
                    ? '<span class="inline-flex items-center gap-1 rounded-full bg-[#ECF5F4] px-2 py-0.5 text-[11px] font-semibold text-[#2D7A76] sm:text-[10px]"><span class="h-1.5 w-1.5 rounded-full bg-[#10B981]"></span>AI</span>'
                    : ''
                }
                ${
                  item.hands
                    ? `<span class="ml-auto text-xs font-medium text-[#6E8184] sm:text-[11px]">${escapeHtml(item.hands)}</span>`
                    : ''
                }
              </div>

              <div class="flex items-center justify-between gap-2">
                <h3 class="font-heading truncate text-base font-bold text-[#1E2F32] transition group-hover:text-[#2D7A76] sm:text-[15px]">${escapeHtml(item.word)}</h3>
                <div class="flex shrink-0 items-center gap-1.5 sm:gap-1">
                  ${
                    state.isAdmin
                      ? `<button
                          type="button"
                          data-dict-quick-upload="${escapeHtml(item.id)}"
                          class="flex h-11 w-11 items-center justify-center rounded-full border border-[#A7BCBD]/40 bg-[#F9FAF7] text-[#B84562] transition hover:border-[#E5A9A9] hover:bg-[#FBF1F1] sm:h-8 sm:w-8"
                          title="Unggah foto / video ${escapeHtml(item.word)} (Admin)"
                          aria-label="Unggah foto atau video ${escapeHtml(item.word)}"
                        >
                          <i data-lucide="image-plus" class="h-4 w-4 sm:h-3.5 sm:w-3.5"></i>
                        </button>`
                      : ''
                  }
                  <button
                    type="button"
                    data-dict-quick-speak="${escapeHtml(item.speakWord || item.word)}"
                    class="flex h-11 w-11 items-center justify-center rounded-full border border-[#A7BCBD]/40 bg-[#F9FAF7] text-[#4A5D60] transition hover:border-[#6BB1AD] hover:bg-[#ECF5F4] hover:text-[#2D7A76] sm:h-8 sm:w-8"
                    title="Dengarkan pengucapan ${escapeHtml(item.word)}"
                    aria-label="Dengarkan pengucapan ${escapeHtml(item.word)}"
                  >
                    <i data-lucide="volume-2" class="h-4 w-4 sm:h-3.5 sm:w-3.5"></i>
                  </button>
                </div>
              </div>

              <p class="mt-1.5 line-clamp-2 flex-1 text-sm leading-relaxed text-[#6E8184] sm:text-xs">${escapeHtml(item.shortDesc)}</p>

              <button
                type="button"
                data-dict-open="${escapeHtml(item.id)}"
                class="mt-3 flex min-h-[44px] w-full items-center justify-between border-t border-[#A7BCBD]/40 pt-2.5 text-left text-sm font-semibold text-[#2D7A76] transition hover:text-[#23615E] sm:min-h-0 sm:text-xs"
              >
                <span>Lihat panduan lengkap</span>
                <i data-lucide="arrow-right" class="h-4 w-4 transition group-hover:translate-x-0.5 sm:h-3.5 sm:w-3.5"></i>
              </button>
            </div>
          </article>
        `;
      })
      .join('');

    if (window.lucide) window.lucide.createIcons({ nodes: [grid] });
  }

  function openDictionaryModal(itemId) {
    const item = DICTIONARY_ITEMS.find((i) => i.id === itemId);
    if (!item) return;
    state.activeModalItem = item;

    const modal = document.getElementById('dictionary-modal');
    if (!modal) return;

    const sysEl = document.getElementById('modal-dict-system');
    const catEl = document.getElementById('modal-dict-category');
    const handsEl = document.getElementById('modal-dict-hands');
    const aiBadgeEl = document.getElementById('modal-dict-ai-badge');
    const titleEl = document.getElementById('modal-dict-title');
    const sumEl = document.getElementById('modal-dict-summary');
    const illEl = document.getElementById('modal-dict-illustration');
    const stepsEl = document.getElementById('modal-dict-steps');

    if (sysEl) sysEl.textContent = item.system;
    if (catEl) catEl.textContent = item.category;
    if (handsEl) handsEl.textContent = item.hands || '1 Tangan';
    if (aiBadgeEl) {
      const activeAi = isItemSupportedByModel(item);
      aiBadgeEl.classList.toggle('hidden', !activeAi);
      aiBadgeEl.classList.toggle('inline-flex', activeAi);
    }
    if (titleEl) titleEl.textContent = item.word;
    if (sumEl) sumEl.textContent = item.shortDesc;
    if (illEl) {
      illEl.innerHTML = buildDictionaryVisual(item, true);
      if (window.lucide) window.lucide.createIcons({ nodes: [illEl] });
    }
    if (stepsEl) {
      stepsEl.innerHTML = item.steps
        .map(
          (step, idx) => `
            <li class="flex items-start gap-2.5 rounded-[12px] border border-[#A7BCBD]/40 bg-[#F9FAF7] p-3">
              <span class="font-mono-tabular flex h-6 w-6 shrink-0 items-center justify-center rounded-[8px] bg-[#ECF5F4] text-xs font-bold text-[#2D7A76]">${idx + 1}</span>
              <span class="leading-relaxed text-[#1E2F32]">${escapeHtml(step)}</span>
            </li>
          `
        )
        .join('');
    }

    modal.classList.remove('hidden');
    modal.classList.add('flex');
  }

  function stepDictionaryModal(delta) {
    if (!state.activeModalItem) return;
    const pool = state.dictFilteredIds.length > 0
      ? state.dictFilteredIds
      : DICTIONARY_ITEMS.map((i) => i.id);
    const idx = pool.indexOf(state.activeModalItem.id);
    if (idx === -1) return;
    const nextIdx = (idx + delta + pool.length) % pool.length;
    openDictionaryModal(pool[nextIdx]);
  }

  async function syncKamusImagesFromBackend() {
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/kamus/images`, { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      if (data && typeof data.images === 'object') {
        state.customKamusImages = { ...state.customKamusImages, ...data.images };
        renderDictionary();
        if (state.activeModalItem) {
          openDictionaryModal(state.activeModalItem.id);
        }
      }
    } catch {
      // Abaikan jika backend offline
    }
  }

  async function uploadKamusImageForItem(item, file) {
    if (!item || !file) return;
    if (!state.isAdmin) {
      openAdminLoginModal('Silakan login sebagai Admin untuk mengubah foto/video Kamus.');
      return;
    }
    const uploadKey = item.letterKey ? item.letterKey.toLowerCase() : item.id;
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/kamus/images/${encodeURIComponent(uploadKey)}`, {
        method: 'POST',
        credentials: 'include',
        body: formData,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Gagal mengunggah gambar');

      state.customKamusImages[uploadKey] = {
        url: data.media_url || data.image_url,
        type: data.media_type || 'image',
      };
      renderDictionary();
      if (state.activeModalItem && state.activeModalItem.id === item.id) {
        openDictionaryModal(item.id);
      }
      const mediaWord = data.media_type === 'video' ? 'Video' : 'Foto';
      showToast(`${mediaWord} untuk "${item.word}" berhasil dipasang!`, 'success');
    } catch (err) {
      showToast(err?.message || 'Gagal mengunggah media kamus.', 'error');
    }
  }

  let pendingUploadItem = null;

  function closeDictionaryModal() {
    const modal = document.getElementById('dictionary-modal');
    if (!modal) return;
    // Hentikan video yang sedang diputar agar suara tidak terus berjalan di latar belakang
    const illEl = document.getElementById('modal-dict-illustration');
    if (illEl) {
      illEl.querySelectorAll('video').forEach((v) => {
        try {
          v.pause();
          v.removeAttribute('src');
          v.load();
        } catch {
          // Abaikan error saat membersihkan video
        }
      });
      illEl.innerHTML = '';
    }
    modal.classList.add('hidden');
    modal.classList.remove('flex');
    state.activeModalItem = null;
  }

  // --------------------------------------------------------------------------
  // Riwayat Terjemahan (CRUD + Ekspor CSV + Sinkronisasi Backend/Local)
  // --------------------------------------------------------------------------
  function loadLocalHistory() {
    try {
      const raw = localStorage.getItem(STORAGE_KEYS.HISTORY);
      const parsed = raw ? JSON.parse(raw) : [];
      state.history = Array.isArray(parsed) ? parsed : [];
    } catch {
      state.history = [];
    }
  }

  function saveLocalHistory() {
    try {
      localStorage.setItem(STORAGE_KEYS.HISTORY, JSON.stringify(state.history));
    } catch {
      // Abaikan
    }
  }

  async function syncHistoryFromBackend() {
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/history`, { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data)) {
        state.history = data;
        saveLocalHistory();
        renderHistory();
      }
    } catch {
      renderHistory();
    }
  }

  async function addHistoryEntry(text, mode) {
    const cleaned = String(text || '').trim();
    if (!cleaned) {
      showToast('Masukkan atau hasilkan teks terlebih dahulu sebelum menyimpan.', 'warning');
      return;
    }

    if (state.browserAiMode && !state.backendOnline) {
      const localItem = {
        id: `local-${Date.now()}`,
        text: cleaned,
        mode,
        timestamp: new Date().toISOString(),
      };
      state.history.unshift(localItem);
      saveLocalHistory();
      renderHistory();
      showToast('Terjemahan berhasil disimpan ke Riwayat.', 'success');
      return;
    }

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/history`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: cleaned, mode }),
      });
      if (!res.ok) throw new Error('HTTP error');
      const created = await res.json();
      state.history.unshift(created);
      saveLocalHistory();
      renderHistory();
      showToast('Terjemahan berhasil disimpan ke Riwayat.', 'success');
    } catch {
      // Fallback simpan lokal jika server sedang offline
      const localItem = {
        id: `local-${Date.now()}`,
        text: cleaned,
        mode,
        timestamp: new Date().toISOString(),
      };
      state.history.unshift(localItem);
      saveLocalHistory();
      renderHistory();
      showToast('Terjemahan berhasil disimpan ke Riwayat.', 'success');
    }
  }

  async function deleteHistoryEntry(id) {
    state.history = state.history.filter((item) => item.id !== id);
    saveLocalHistory();
    renderHistory();

    if (state.browserAiMode && !state.backendOnline) {
      showToast('Item riwayat dihapus.', 'info');
      return;
    }

    try {
      await fetch(`${getApiBaseUrl()}/api/history/${encodeURIComponent(id)}`, {
        method: 'DELETE',
      });
      showToast('Item riwayat dihapus.', 'info');
    } catch {
      showToast('Item riwayat dihapus.', 'info');
    }
  }

  async function clearAllHistory() {
    state.history = [];
    saveLocalHistory();
    renderHistory();
    closeConfirmClearModal();

    if (state.browserAiMode && !state.backendOnline) {
      showToast('Seluruh riwayat terjemahan berhasil dihapus.', 'success');
      return;
    }

    try {
      await fetch(`${getApiBaseUrl()}/api/history`, { method: 'DELETE' });
      showToast('Seluruh riwayat terjemahan berhasil dihapus.', 'success');
    } catch {
      showToast('Seluruh riwayat terjemahan berhasil dihapus.', 'success');
    }
  }

  function exportHistoryCsv() {
    if (state.history.length === 0) {
      showToast('Belum ada data riwayat untuk diekspor.', 'warning');
      return;
    }

    // Sanitasi CSV Formula Injection (mencegah sel berawalan =, +, -, @ dieksekusi Excel)
    const csvEscape = (value) => {
      let str = String(value ?? '');
      if (/^[=+\-@\t\r]/.test(str)) {
        str = `'${str}`;
      }
      return `"${str.replace(/"/g, '""')}"`;
    };
    const headers = ['ID', 'Tanggal & Waktu', 'Mode', 'Teks Terjemahan'];
    const rows = state.history.map((item) => [
      csvEscape(item.id),
      csvEscape(formatTimestamp(item.timestamp)),
      csvEscape(item.mode),
      csvEscape(item.text),
    ]);

    const csvContent = '\uFEFF' + [headers.join(','), ...rows.map((r) => r.join(','))].join('\r\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const dateStamp = new Date().toISOString().slice(0, 10).replace(/-/g, '');
    link.href = url;
    link.download = `riwayat-isyaratku-${dateStamp}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showToast('File CSV riwayat berhasil diunduh.', 'success');
  }

  function renderHistory() {
    const listEl = document.getElementById('history-list');
    const emptyEl = document.getElementById('history-empty');
    const emptyTitle = document.getElementById('history-empty-title');
    const emptyDesc = document.getElementById('history-empty-desc');

    // Update statistik Beranda & badge Sidebar
    const statHistory = document.getElementById('stat-total-history');
    if (statHistory) statHistory.textContent = String(state.history.length);

    const sidebarBadge = document.getElementById('sidebar-history-badge');
    if (sidebarBadge) sidebarBadge.textContent = String(state.history.length);

    const mobileBottomBadge = document.getElementById('mobile-bottom-history-badge');
    if (mobileBottomBadge) {
      mobileBottomBadge.textContent = state.history.length > 99 ? '99+' : String(state.history.length);
      mobileBottomBadge.classList.toggle('hidden', state.history.length === 0);
    }

    // Status tombol header Riwayat (disabled ketika jumlah riwayat 0)
    const isHistoryEmpty = state.history.length === 0;
    const exportBtn = document.getElementById('btn-export-csv');
    const clearAllBtn = document.getElementById('btn-clear-all-history');
    if (exportBtn) exportBtn.disabled = isHistoryEmpty;
    if (clearAllBtn) clearAllBtn.disabled = isHistoryEmpty;
    updateTopbarContextUI();

    if (!listEl) return;

    const q = state.historyQuery.trim().toLowerCase();
    const filter = state.historyFilter;

    const filtered = state.history.filter((item) => {
      const matchesMode = filter === 'Semua' || item.mode === filter;
      const matchesText = !q || String(item.text || '').toLowerCase().includes(q);
      return matchesMode && matchesText;
    });

    if (filtered.length === 0) {
      listEl.innerHTML = '';
      emptyEl?.classList.remove('hidden');
      if (state.history.length > 0 && (q || filter !== 'Semua')) {
        if (emptyTitle) emptyTitle.textContent = 'Tidak ada riwayat yang cocok';
        if (emptyDesc) emptyDesc.textContent = 'Coba kata kunci pencarian lain atau pilih filter mode Semua.';
      } else {
        if (emptyTitle) emptyTitle.textContent = 'Belum ada riwayat terjemahan';
        if (emptyDesc) {
          emptyDesc.textContent = 'Buka halaman Penerjemah Isyarat dan klik tombol Simpan agar catatan komunikasi Anda tersimpan rapi di sini.';
        }
      }
      return;
    }

    emptyEl?.classList.add('hidden');
    listEl.innerHTML = filtered
      .map((item) => {
        const badgeStyle =
          item.mode === 'BISINDO'
            ? 'bg-[#ECF5F4] text-[#2D7A76]'
            : 'bg-[#FBF1F1] text-[#B84562]';
        return `
          <div class="editorial-card editorial-card-interactive p-4 sm:p-5">
            <div class="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div class="min-w-0 flex-1 space-y-2">
                <div class="flex flex-wrap items-center gap-2.5">
                  <span class="rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${badgeStyle}">${escapeHtml(item.mode)}</span>
                  <span class="font-mono-tabular inline-flex items-center gap-1.5 text-xs text-[#6E8184]">
                    <i data-lucide="clock" class="h-3.5 w-3.5"></i>
                    ${escapeHtml(formatTimestamp(item.timestamp))}
                  </span>
                </div>
                <p class="whitespace-pre-wrap break-words text-[15px] font-medium leading-relaxed text-[#1E2F32]">${escapeHtml(item.text)}</p>
              </div>
              <div class="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  data-history-action="speak"
                  data-id="${escapeHtml(item.id)}"
                  class="inline-flex min-h-[44px] min-w-[44px] flex-1 items-center justify-center gap-1.5 rounded-[12px] border border-[#A7BCBD]/40 bg-[#F9FAF7] px-3 py-2 text-sm font-semibold text-[#4A5D60] transition hover:border-[#6BB1AD] hover:bg-[#ECF5F4] hover:text-[#2D7A76] sm:min-h-0 sm:min-w-0 sm:flex-none sm:rounded-[10px] sm:text-xs"
                  title="Putar Suara"
                >
                  <i data-lucide="volume-2" class="h-4 w-4 sm:h-3.5 sm:w-3.5"></i>
                  <span>Suara</span>
                </button>
                <button
                  type="button"
                  data-history-action="copy"
                  data-id="${escapeHtml(item.id)}"
                  class="inline-flex min-h-[44px] min-w-[44px] flex-1 items-center justify-center gap-1.5 rounded-[12px] border border-[#A7BCBD]/40 bg-[#F9FAF7] px-3 py-2 text-sm font-semibold text-[#4A5D60] transition hover:border-[#6BB1AD] hover:bg-[#ECF5F4] hover:text-[#2D7A76] sm:min-h-0 sm:min-w-0 sm:flex-none sm:rounded-[10px] sm:text-xs"
                  title="Salin Teks"
                >
                  <i data-lucide="copy" class="h-4 w-4 sm:h-3.5 sm:w-3.5"></i>
                  <span>Salin</span>
                </button>
                <button
                  type="button"
                  data-history-action="delete"
                  data-id="${escapeHtml(item.id)}"
                  class="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-[12px] border border-[#A7BCBD]/40 bg-[#F9FAF7] text-[#6E8184] transition hover:border-red-200 hover:bg-[#FBF1F1] hover:text-[#B84562] sm:h-auto sm:w-auto sm:rounded-[10px] sm:p-2"
                  title="Hapus Item"
                  aria-label="Hapus item riwayat"
                >
                  <i data-lucide="trash-2" class="h-4 w-4 sm:h-3.5 sm:w-3.5"></i>
                </button>
              </div>
            </div>
          </div>
        `;
      })
      .join('');

    if (window.lucide) window.lucide.createIcons({ nodes: [listEl] });
  }

  function openConfirmClearModal() {
    if (state.history.length === 0) {
      showToast('Riwayat sudah kosong.', 'info');
      return;
    }
    const modal = document.getElementById('confirm-clear-modal');
    modal?.classList.remove('hidden');
    modal?.classList.add('flex');
  }

  function closeConfirmClearModal() {
    const modal = document.getElementById('confirm-clear-modal');
    modal?.classList.add('hidden');
    modal?.classList.remove('flex');
  }

  // --------------------------------------------------------------------------
  // Admin Web: Perekam Dataset 30 Frame (dataset/<label>/) & Latih Model
  // --------------------------------------------------------------------------
  function updateDatasetRecordButtonState() {
    const btn = document.getElementById('btn-record-dataset');
    const lbl = document.getElementById('btn-record-dataset-label');
    const targetInput = document.getElementById('dataset-frame-target');
    const target = Math.max(10, Math.min(100, parseInt(targetInput?.value || '30', 10) || 30));
    state.datasetTargetFrames = target;

    if (!btn || !lbl) return;
    if (state.datasetSaving) {
      btn.setAttribute('disabled', 'true');
      lbl.textContent = 'Menyimpan ke dataset/...';
    } else if (state.datasetRecording) {
      btn.removeAttribute('disabled');
      lbl.textContent = `Hentikan Perekaman (${state.datasetRecordedFrames.length}/${target})`;
    } else {
      lbl.textContent = `Rekam ${target} Frame`;
      if (state.datasetCamActive) btn.removeAttribute('disabled');
      else btn.setAttribute('disabled', 'true');
    }
  }

  async function startDatasetCamera() {
    // Matikan kamera Penerjemah bila sedang aktif agar webcam tidak bentrok
    if (state.cameraActive) {
      stopCamera();
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast('Browser tidak mendukung akses kamera pada alamat ini.', 'error');
      return;
    }

    try {
      if (state.datasetStream) {
        state.datasetStream.getTracks().forEach((t) => t.stop());
        state.datasetStream = null;
      }
      const selectedDeviceId =
        document.getElementById('dataset-camera-select')?.value ||
        document.getElementById('camera-device-select')?.value ||
        '';
      const stream = await requestCameraStream(selectedDeviceId);
      state.datasetStream = stream;
      state.datasetCamActive = true;
      state.datasetInFlight = false;

      const video = document.getElementById('dataset-video');
      if (video) {
        video.srcObject = stream;
        video.classList.remove('hidden');
        await safePlayVideo(video);
      }
      const activeTrackDevId = stream.getVideoTracks()[0]?.getSettings?.()?.deviceId || '';
      await populateCameraDevices(selectedDeviceId || activeTrackDevId);
      document.getElementById('dataset-overlay-canvas')?.classList.remove('hidden');
      document.getElementById('dataset-camera-placeholder')?.classList.add('hidden');
      document.getElementById('btn-dataset-start-cam')?.setAttribute('disabled', 'true');
      document.getElementById('btn-dataset-stop-cam')?.removeAttribute('disabled');

      const dot = document.getElementById('dataset-status-dot');
      const txt = document.getElementById('dataset-status-text');
      if (dot) dot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-[#10B981]';
      if (txt) txt.textContent = 'Kamera Siaga — Sensor 21 Titik Aktif';

      updateDatasetRecordButtonState();
      startDatasetFrameLoop();
      showToast('Kamera perekam dataset aktif.', 'success');
    } catch (err) {
      state.datasetCamActive = false;
      const hint =
        err?.name === 'NotReadableError'
          ? 'Kamera sedang dipakai tab/aplikasi lain (tutup tab Vercel / OBS / Zoom lalu coba lagi).'
          : err?.name === 'NotAllowedError'
            ? 'Izin kamera ditolak browser. Klik ikon gembok di kiri alamat URL lalu Izinkan Kamera.'
            : `${err?.name || 'Error'}: ${err?.message || 'Coba pilih kamera lain di dropdown.'}`;
      showToast(`Gagal mengaktifkan kamera: ${hint}`, 'error');
    }
  }

  function stopDatasetCamera() {
    if (state.datasetLoopTimer) {
      clearTimeout(state.datasetLoopTimer);
      clearInterval(state.datasetLoopTimer);
      state.datasetLoopTimer = null;
    }
    if (state.datasetStream) {
      state.datasetStream.getTracks().forEach((t) => t.stop());
      state.datasetStream = null;
    }
    state.datasetCamActive = false;
    state.datasetRecording = false;
    state.datasetRecordedFrames = [];
    state.datasetInFlight = false;

    const video = document.getElementById('dataset-video');
    if (video) {
      video.pause();
      video.srcObject = null;
      video.classList.add('hidden');
    }
    const overlay = document.getElementById('dataset-overlay-canvas');
    if (overlay) {
      overlay.classList.add('hidden');
      const ctx = overlay.getContext('2d');
      if (ctx) ctx.clearRect(0, 0, overlay.width, overlay.height);
    }

    document.getElementById('dataset-camera-placeholder')?.classList.remove('hidden');
    document.getElementById('dataset-progress-overlay')?.classList.add('hidden');
    document.getElementById('btn-dataset-start-cam')?.removeAttribute('disabled');
    document.getElementById('btn-dataset-stop-cam')?.setAttribute('disabled', 'true');

    const dot = document.getElementById('dataset-status-dot');
    const txt = document.getElementById('dataset-status-text');
    const handEl = document.getElementById('dataset-hand-indicator');
    if (dot) dot.className = 'h-2 w-2 rounded-full bg-slate-400';
    if (txt) txt.textContent = 'Kamera Nonaktif';
    if (handEl) handEl.textContent = 'Tangan: 0';

    updateDatasetRecordButtonState();
  }

  function startDatasetFrameLoop() {
    if (state.datasetLoopTimer) {
      clearTimeout(state.datasetLoopTimer);
      clearInterval(state.datasetLoopTimer);
      state.datasetLoopTimer = null;
    }

    const video = document.getElementById('dataset-video');
    const canvas = document.getElementById('dataset-capture-canvas');
    if (!video || !canvas) return;
    const ctx = canvas.getContext('2d');

    const scheduleNext = (delayMs) => {
      if (!state.datasetCamActive) return;
      state.datasetLoopTimer = setTimeout(tick, delayMs);
    };

    const tick = async () => {
      if (!state.datasetCamActive) return;
      if (state.datasetInFlight || state.datasetSaving || video.readyState < 2) {
        scheduleNext(100);
        return;
      }

      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const targetW = 320;
      const targetH = Math.max(180, Math.round((vh / vw) * targetW));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frameDataUrl = canvas.toDataURL('image/jpeg', 0.58);

      state.datasetInFlight = true;
      try {
        const res = await fetch(`${getApiBaseUrl()}/api/dataset/extract-frame`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'include',
          body: JSON.stringify({ frame: frameDataUrl }),
        });
        if (!res.ok) return;
        const data = await res.json();
        if (!state.datasetCamActive) return;

        drawHandLandmarks(data.landmarks || [], 'dataset-overlay-canvas', 'dataset-video', true);
        const handEl = document.getElementById('dataset-hand-indicator');
        if (handEl) {
          handEl.textContent = data.hands_detected ? `Tangan: ${data.hand_count} (21 Titik OK)` : 'Tangan: 0 (Arahkan tangan)';
        }

        if (state.datasetRecording && data.hands_detected && Array.isArray(data.features_129) && data.features_129.length === 129) {
          state.datasetRecordedFrames.push({
            frame_index: state.datasetRecordedFrames.length,
            hand_count: data.hand_count,
            hands_xyz: data.hands_xyz,
            features_129: data.features_129,
          });

          const count = state.datasetRecordedFrames.length;
          const target = state.datasetTargetFrames;
          const pct = Math.min(100, Math.round((count / target) * 100));
          const countEl = document.getElementById('dataset-progress-count');
          const barEl = document.getElementById('dataset-progress-bar');
          if (countEl) countEl.textContent = `${count} / ${target} frame`;
          if (barEl) barEl.style.width = `${pct}%`;
          updateDatasetRecordButtonState();

          if (count >= target) {
            state.datasetRecording = false;
            await finalizeDatasetRecording();
          }
        }
      } catch {
        // Abaikan error jaringan sesaat
      } finally {
        state.datasetInFlight = false;
        scheduleNext(state.datasetRecording ? 75 : 110);
      }
    };

    scheduleNext(60);
  }

  function toggleDatasetRecording() {
    if (!state.datasetCamActive || state.datasetSaving) return;

    if (state.datasetRecording) {
      state.datasetRecording = false;
      state.datasetRecordedFrames = [];
      document.getElementById('dataset-progress-overlay')?.classList.add('hidden');
      const dot = document.getElementById('dataset-status-dot');
      const txt = document.getElementById('dataset-status-text');
      if (dot) dot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-[#10B981]';
      if (txt) txt.textContent = 'Kamera Siaga — Sensor 21 Titik Aktif';
      updateDatasetRecordButtonState();
      showToast('Perekaman dibatalkan.', 'info');
      return;
    }

    const label = (document.getElementById('dataset-label-input')?.value || '').trim();
    if (!label) {
      showToast('Isi nama label/kata isyarat terlebih dahulu (misal: Halo).', 'warning');
      document.getElementById('dataset-label-input')?.focus();
      return;
    }

    updateDatasetRecordButtonState();
    state.datasetRecordedFrames = [];
    state.datasetRecording = true;

    const progOverlay = document.getElementById('dataset-progress-overlay');
    const progLbl = document.getElementById('dataset-progress-label');
    const progCnt = document.getElementById('dataset-progress-count');
    const progBar = document.getElementById('dataset-progress-bar');
    if (progLbl) progLbl.textContent = `Merekam label "${label}"...`;
    if (progCnt) progCnt.textContent = `0 / ${state.datasetTargetFrames} frame`;
    if (progBar) progBar.style.width = '0%';
    progOverlay?.classList.remove('hidden');

    const dot = document.getElementById('dataset-status-dot');
    const txt = document.getElementById('dataset-status-text');
    if (dot) dot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-[#EF4444]';
    if (txt) txt.textContent = `MEREKAM "${label}"...`;
    updateDatasetRecordButtonState();
  }

  async function finalizeDatasetRecording() {
    const label = (document.getElementById('dataset-label-input')?.value || '').trim();
    const framesToSave = [...state.datasetRecordedFrames];
    state.datasetRecordedFrames = [];
    state.datasetSaving = true;
    updateDatasetRecordButtonState();

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/dataset/save`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ label, frames: framesToSave }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || 'Gagal menyimpan dataset');
      }
      const saved = await res.json();
      const lastSavedEl = document.getElementById('dataset-last-saved');
      if (lastSavedEl) {
        lastSavedEl.textContent = `Tersimpan (${saved.frame_count} frame): ${saved.json_file}`;
      }
      showToast(`Berhasil merekam ${saved.frame_count} frame untuk "${saved.label}"!`, 'success');
      await fetchDatasetFolders();
    } catch (err) {
      showToast(err?.message || 'Gagal menyimpan rekaman dataset.', 'error');
    } finally {
      state.datasetSaving = false;
      document.getElementById('dataset-progress-overlay')?.classList.add('hidden');
      const dot = document.getElementById('dataset-status-dot');
      const txt = document.getElementById('dataset-status-text');
      if (state.datasetCamActive) {
        if (dot) dot.className = 'status-dot-pulse h-2 w-2 rounded-full bg-[#10B981]';
        if (txt) txt.textContent = 'Kamera Siaga — Sensor 21 Titik Aktif';
      }
      updateDatasetRecordButtonState();
    }
  }

  async function fetchDatasetFolders() {
    if (!state.isAdmin) return;
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/dataset`, {
        cache: 'no-store',
        credentials: 'include',
      });
      if (!res.ok) return;
      const data = await res.json();
      renderDatasetFolders(data);
    } catch {
      // Abaikan jika backend offline
    }
  }

  function renderDatasetFolders(data) {
    const grid = document.getElementById('dataset-folders-grid');
    const empty = document.getElementById('dataset-folders-empty');
    const summary = document.getElementById('dataset-summary-text');
    const badge = document.getElementById('sidebar-dataset-badge');

    const items = Array.isArray(data?.items) ? data.items : [];
    if (badge) badge.textContent = String(items.length);
    if (summary) {
      summary.textContent = `${data?.total_labels || 0} label • ${data?.total_clips || 0} klip • ${data?.total_frames || 0} total frame`;
    }

    if (!grid) return;
    if (items.length === 0) {
      grid.innerHTML = '';
      empty?.classList.remove('hidden');
      return;
    }

    empty?.classList.add('hidden');
    grid.innerHTML = items
      .map(
        (item) => `
        <div class="flex items-start justify-between gap-3 rounded-2xl border border-slate-200/80 bg-slate-50/70 p-4">
          <div class="min-w-0 flex-1">
            <div class="flex items-center gap-2">
              <span class="truncate font-heading text-sm font-bold text-slate-900">${escapeHtml(item.label)}</span>
              <span class="rounded-md bg-emerald-50 px-1.5 py-0.5 text-[10px] font-bold text-emerald-700">JSON${item.has_csv ? ' + CSV' : ''}</span>
            </div>
            <p class="mt-0.5 truncate font-mono text-[11px] text-slate-500">${escapeHtml(item.path)}</p>
            <p class="mt-1.5 text-xs font-medium text-slate-600">${item.clips} klip • ${item.total_frames} frame</p>
          </div>
          <button
            type="button"
            data-delete-dataset-folder="${escapeHtml(item.folder)}"
            class="rounded-xl border border-slate-200 bg-white p-2 text-slate-500 transition hover:border-red-200 hover:bg-red-50 hover:text-[#EF4444]"
            title="Hapus folder label ini"
            aria-label="Hapus label ${escapeHtml(item.label)}"
          >
            <i data-lucide="trash-2" class="h-3.5 w-3.5"></i>
          </button>
        </div>
      `
      )
      .join('');

    if (window.lucide) window.lucide.createIcons({ nodes: [grid] });
  }

  async function deleteDatasetFolder(folderName) {
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/dataset/${encodeURIComponent(folderName)}`, {
        method: 'DELETE',
        credentials: 'include',
      });
      if (!res.ok) throw new Error('Gagal menghapus');
      showToast(`Folder dataset/${folderName}/ dihapus.`, 'info');
      await fetchDatasetFolders();
    } catch {
      showToast('Gagal menghapus folder label dataset.', 'error');
    }
  }

  async function trainModelFromWeb() {
    if (state.datasetTraining) return;
    const btn = document.getElementById('btn-train-dataset');
    const lbl = document.getElementById('btn-train-dataset-label');
    const includeBase = Boolean(document.getElementById('dataset-include-base')?.checked);

    state.datasetTraining = true;
    btn?.setAttribute('disabled', 'true');
    if (lbl) lbl.textContent = 'Sedang Melatih Model...';
    showToast('Memulai pelatihan model CV, mohon tunggu sekitar 15–45 detik...', 'info');

    try {
      const res = await fetch(`${getApiBaseUrl()}/api/dataset/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ include_base_csv: includeBase }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'Gagal melatih model');

      const accPct = Math.round(Number(data.accuracy || 0) * 100);
      showToast(
        `Model berhasil diperbarui! ${data.num_classes} kelas (${data.total_samples} sampel) — Akurasi uji ${accPct}%.`,
        'success'
      );
      await checkBackendHealth();
    } catch (err) {
      showToast(err?.message || 'Pelatihan model gagal.', 'error');
    } finally {
      state.datasetTraining = false;
      btn?.removeAttribute('disabled');
      if (lbl) lbl.textContent = 'Latih & Perbarui Model CV';
    }
  }

  // --------------------------------------------------------------------------
  // Registrasi Event Listener & Inisialisasi
  // --------------------------------------------------------------------------
  function bindEvents() {
    // Sidebar mobile drawer
    document.getElementById('sidebar-open-btn')?.addEventListener('click', openMobileSidebar);
    document.getElementById('sidebar-close-btn')?.addEventListener('click', closeMobileSidebar);
    document.getElementById('sidebar-backdrop')?.addEventListener('click', closeMobileSidebar);

    // Navigasi SPA via klik link sidebar, bottom nav mobile, & tombol CTA
    document.querySelectorAll('.nav-item, .mobile-nav-item').forEach((link) => {
      link.addEventListener('click', (e) => {
        e.preventDefault();
        navigateTo(link.dataset.route);
      });
    });

    document.querySelectorAll('[data-nav-target]').forEach((btn) => {
      btn.addEventListener('click', () => navigateTo(btn.dataset.navTarget));
    });

    window.addEventListener('hashchange', () => {
      const hashRoute = window.location.hash.replace('#', '') || 'beranda';
      navigateTo(hashRoute, false);
    });

    // Mode bahasa BISINDO / SIBI
    document.querySelectorAll('.mode-toggle-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.activeMode = btn.dataset.modeBtn === 'SIBI' ? 'SIBI' : 'BISINDO';
        state.settings.default_mode = state.activeMode;
        saveLocalSettings();
        updateModeUI();
        if (state.backendOnline) {
          fetch(`${getApiBaseUrl()}/api/settings`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ default_mode: state.activeMode }),
          }).catch(() => {});
        }
        showToast(`Mode bahasa diubah ke ${state.activeMode}.`, 'info');
      });
    });

    // Kamera & Diagnostik
    document.getElementById('btn-start-camera')?.addEventListener('click', startCamera);
    document.getElementById('btn-stop-camera')?.addEventListener('click', stopCamera);
    document.getElementById('camera-device-select')?.addEventListener('change', async () => {
      if (state.cameraActive) {
        stopCamera();
        // Beri jeda singkat agar hardware kamera Android selesai melepas kamera sebelumnya
        await new Promise((resolve) => setTimeout(resolve, 180));
        await startCamera();
      }
    });
    document.getElementById('toggle-hand-sensor')?.addEventListener('change', (e) => {
      state.showHandSensor = Boolean(e.target.checked);
      if (!state.showHandSensor) clearLandmarkOverlay();
    });
    document.getElementById('btn-refresh-health')?.addEventListener('click', async () => {
      await checkBackendHealth();
      showToast('Status backend & model diperbarui.', 'info');
    });

    // Panel Hasil Terjemahan & TTS
    const outputArea = document.getElementById('translation-output');
    outputArea?.addEventListener('input', updateCharCount);

    document.getElementById('btn-speak-tts')?.addEventListener('click', () => {
      if (state.isSpeaking && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        state.isSpeaking = false;
        const statusEl = document.getElementById('tts-status-indicator');
        const speakLabel = document.getElementById('btn-speak-label');
        if (statusEl) statusEl.textContent = 'Suara Indonesia siap';
        if (speakLabel) speakLabel.textContent = 'Ucapkan Suara';
        return;
      }
      speakText(outputArea?.value || '');
    });

    document.getElementById('btn-copy-text')?.addEventListener('click', () => {
      copyToClipboard(outputArea?.value || '');
    });

    document.getElementById('btn-save-history')?.addEventListener('click', () => {
      addHistoryEntry(outputArea?.value || '', state.activeMode);
    });

    document.getElementById('btn-clear-text')?.addEventListener('click', () => {
      if (outputArea) outputArea.value = '';
      updateCharCount();
      showToast('Area teks dibersihkan.', 'info');
    });

    // Kamus: Pencarian, Tab Filter, & Klik Kartu
    document.getElementById('dictionary-search')?.addEventListener('input', (e) => {
      state.dictQuery = e.target.value;
      renderDictionary();
    });

    document.querySelectorAll('.dict-tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.dictFilter = btn.dataset.dictFilter || 'Semua';
        document.querySelectorAll('.dict-tab-btn').forEach((b) => {
          const active = b === btn;
          b.setAttribute('aria-selected', active ? 'true' : 'false');
          b.classList.toggle('bg-[#2D7A76]', active);
          b.classList.toggle('border-[#2D7A76]', active);
          b.classList.toggle('text-white', active);
          b.classList.toggle('bg-[#F9FAF7]', !active);
          b.classList.toggle('border-[#A7BCBD]/40', !active);
          b.classList.toggle('text-[#4A5D60]', !active);
        });
        renderDictionary();
      });
    });

    document.getElementById('dictionary-az-bar')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-jump-letter]');
      if (!btn) return;
      const letter = btn.dataset.jumpLetter;
      openDictionaryModal(`huruf-${letter.toLowerCase()}`);
    });

    const dictGrid = document.getElementById('dictionary-grid');
    dictGrid?.addEventListener('click', (e) => {
      const uploadBtn = e.target.closest('[data-dict-quick-upload]');
      if (uploadBtn) {
        e.stopPropagation();
        const item = DICTIONARY_ITEMS.find((i) => i.id === uploadBtn.dataset.dictQuickUpload);
        if (item) {
          pendingUploadItem = item;
          document.getElementById('modal-dict-upload-input')?.click();
        }
        return;
      }
      const speakBtn = e.target.closest('[data-dict-quick-speak]');
      if (speakBtn) {
        e.stopPropagation();
        speakText(speakBtn.dataset.dictQuickSpeak || '');
        return;
      }
      const card = e.target.closest('.dict-card');
      if (card) openDictionaryModal(card.dataset.dictId);
    });
    dictGrid?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        const card = e.target.closest('.dict-card');
        if (card) {
          e.preventDefault();
          openDictionaryModal(card.dataset.dictId);
        }
      }
    });

    document.getElementById('modal-dict-close')?.addEventListener('click', closeDictionaryModal);
    document.getElementById('modal-dict-prev')?.addEventListener('click', () => stepDictionaryModal(-1));
    document.getElementById('modal-dict-next')?.addEventListener('click', () => stepDictionaryModal(1));
    document.getElementById('modal-dict-upload-btn')?.addEventListener('click', () => {
      pendingUploadItem = state.activeModalItem;
      document.getElementById('modal-dict-upload-input')?.click();
    });
    document.getElementById('modal-dict-upload-input')?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      const targetItem = pendingUploadItem || state.activeModalItem;
      if (file && targetItem) {
        await uploadKamusImageForItem(targetItem, file);
        e.target.value = '';
        pendingUploadItem = null;
      }
    });
    document.getElementById('modal-dict-practice-btn')?.addEventListener('click', () => {
      closeDictionaryModal();
      navigateTo('penerjemah');
    });
    document.getElementById('dictionary-modal')?.addEventListener('click', (e) => {
      if (e.target.id === 'dictionary-modal') closeDictionaryModal();
    });
    document.getElementById('modal-dict-speak-btn')?.addEventListener('click', () => {
      if (state.activeModalItem) {
        speakText(state.activeModalItem.speakWord || state.activeModalItem.word);
      }
    });

    // Riwayat: Pencarian, Filter, Aksi Item, Ekspor CSV, Hapus Semua
    document.getElementById('history-search')?.addEventListener('input', (e) => {
      state.historyQuery = e.target.value;
      renderHistory();
    });

    document.querySelectorAll('.history-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.historyFilter = btn.dataset.historyFilter || 'Semua';
        document.querySelectorAll('.history-filter-btn').forEach((b) => {
          const active = b === btn;
          b.classList.toggle('bg-[#2D7A76]', active);
          b.classList.toggle('border-[#2D7A76]', active);
          b.classList.toggle('text-white', active);
          b.classList.toggle('bg-[#F9FAF7]', !active);
          b.classList.toggle('border-[#A7BCBD]/40', !active);
          b.classList.toggle('text-[#4A5D60]', !active);
        });
        renderHistory();
      });
    });

    document.getElementById('history-list')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-history-action]');
      if (!btn) return;
      const action = btn.dataset.historyAction;
      const item = state.history.find((h) => h.id === btn.dataset.id);
      if (!item) return;

      if (action === 'speak') speakText(item.text);
      else if (action === 'copy') copyToClipboard(item.text);
      else if (action === 'delete') deleteHistoryEntry(item.id);
    });

    document.getElementById('btn-export-csv')?.addEventListener('click', exportHistoryCsv);
    document.getElementById('btn-clear-all-history')?.addEventListener('click', openConfirmClearModal);
    document.getElementById('confirm-clear-cancel')?.addEventListener('click', closeConfirmClearModal);
    document.getElementById('confirm-clear-proceed')?.addEventListener('click', clearAllHistory);
    document.getElementById('confirm-clear-modal')?.addEventListener('click', (e) => {
      if (e.target.id === 'confirm-clear-modal') closeConfirmClearModal();
    });

    // Strip Status Sidebar -> Langsung buka Diagnostik di Penerjemah
    document.getElementById('sidebar-status-strip')?.addEventListener('click', () => {
      navigateTo('penerjemah');
      const diagAccordion = document.getElementById('diagnostics-accordion');
      if (diagAccordion) {
        diagAccordion.open = true;
        setTimeout(() => diagAccordion.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 120);
      }
    });

    // Pengaturan: Live Preview, Progress Track Slider & Status Belum Disimpan
    document.getElementById('settings-form')?.addEventListener('input', () => {
      setSettingsSaveBadge('dirty');
    });

    document.getElementById('setting-full-name')?.addEventListener('input', (e) => {
      const preview = document.getElementById('settings-avatar-preview');
      if (preview) preview.textContent = getInitials(e.target.value);
    });

    document.querySelectorAll('.avatar-swatch').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.avatar-swatch').forEach((s) => s.classList.remove('selected'));
        btn.classList.add('selected');
        const preview = document.getElementById('settings-avatar-preview');
        if (preview) preview.style.backgroundColor = btn.dataset.color;
        setSettingsSaveBadge('dirty');
      });
    });

    document.getElementById('setting-tts-rate')?.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value);
      const label = document.getElementById('setting-tts-rate-val');
      if (label) label.textContent = `${val.toFixed(1)}x`;
      syncRangeProgress(e.target);
    });

    document.getElementById('setting-tts-pitch')?.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value);
      const label = document.getElementById('setting-tts-pitch-val');
      if (label) label.textContent = val.toFixed(1);
      syncRangeProgress(e.target);
    });

    document.getElementById('setting-confidence-threshold')?.addEventListener('input', (e) => {
      const label = document.getElementById('setting-confidence-val');
      if (label) label.textContent = `${e.target.value}%`;
      syncRangeProgress(e.target);
    });

    document.getElementById('btn-test-tts')?.addEventListener('click', () => {
      const liveRate = parseFloat(document.getElementById('setting-tts-rate')?.value || '1.0');
      const livePitch = parseFloat(document.getElementById('setting-tts-pitch')?.value || '1.0');
      const selectedVoice = document.getElementById('setting-tts-voice')?.value || '';
      const prevVoice = state.settings.tts_voice;
      state.settings.tts_voice = selectedVoice;
      speakText('Halo, ini adalah uji coba suara dari aplikasi IsyaratKu.', liveRate, livePitch);
      state.settings.tts_voice = prevVoice;
    });

    document.getElementById('settings-form')?.addEventListener('submit', handleSaveSettings);

    // Halaman Admin Perekam Dataset (#dataset)
    document.getElementById('btn-dataset-start-cam')?.addEventListener('click', startDatasetCamera);
    document.getElementById('btn-dataset-stop-cam')?.addEventListener('click', stopDatasetCamera);
    document.getElementById('dataset-camera-select')?.addEventListener('change', async (e) => {
      const val = e.target.value;
      const mainSel = document.getElementById('camera-device-select');
      if (mainSel && mainSel.value !== val) mainSel.value = val;
      if (state.datasetCamActive) {
        stopDatasetCamera();
        await new Promise((resolve) => setTimeout(resolve, 180));
        await startDatasetCamera();
      }
    });
    document.getElementById('btn-record-dataset')?.addEventListener('click', toggleDatasetRecording);
    document.getElementById('dataset-frame-target')?.addEventListener('input', updateDatasetRecordButtonState);
    document.getElementById('btn-refresh-dataset')?.addEventListener('click', async () => {
      await fetchDatasetFolders();
      showToast('Daftar folder dataset diperbarui.', 'info');
    });
    document.getElementById('btn-train-dataset')?.addEventListener('click', trainModelFromWeb);

    document.querySelectorAll('.quick-label-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const input = document.getElementById('dataset-label-input');
        if (input) {
          input.value = btn.dataset.quickLabel || '';
          input.focus();
        }
      });
    });

    document.getElementById('dataset-folders-grid')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-delete-dataset-folder]');
      if (btn) {
        deleteDatasetFolder(btn.dataset.deleteDatasetFolder);
      }
    });

    // Autentikasi Mode Admin
    document.getElementById('btn-open-admin-login')?.addEventListener('click', () => openAdminLoginModal());
    document.getElementById('btn-admin-logout')?.addEventListener('click', handleAdminLogout);
    document.getElementById('admin-login-close')?.addEventListener('click', closeAdminLoginModal);
    document.getElementById('admin-login-cancel')?.addEventListener('click', closeAdminLoginModal);
    document.getElementById('admin-login-modal')?.addEventListener('click', (e) => {
      if (e.target.id === 'admin-login-modal') closeAdminLoginModal();
    });
    document.getElementById('admin-login-form')?.addEventListener('submit', handleAdminLoginSubmit);
    document.getElementById('admin-change-password-form')?.addEventListener('submit', handleAdminChangePassword);

    // Toggle lihat / sembunyikan password pada modal Login & Ubah Password Admin
    document.querySelectorAll('[data-toggle-password]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetId = btn.dataset.togglePassword;
        const input = targetId ? document.getElementById(targetId) : null;
        if (!input) return;
        const nextVisible = input.type === 'password';
        setPasswordVisibility(targetId, nextVisible);
        input.focus();
      });
    });

    // Tutup modal / drawer via tombol Escape & navigasi flashcard via panah kiri/kanan
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeDictionaryModal();
        closeConfirmClearModal();
        closeAdminLoginModal();
        closeMobileSidebar();
      } else if (state.activeModalItem && e.key === 'ArrowRight') {
        stepDictionaryModal(1);
      } else if (state.activeModalItem && e.key === 'ArrowLeft') {
        stepDictionaryModal(-1);
      }
    });

    // Pastikan kamera dimatikan saat halaman ditutup
    window.addEventListener('beforeunload', () => {
      if (state.mediaStream) {
        state.mediaStream.getTracks().forEach((t) => t.stop());
      }
      if (state.datasetStream) {
        state.datasetStream.getTracks().forEach((t) => t.stop());
      }
    });
  }

  async function init() {
    loadLocalSettings();
    loadLocalHistory();
    applySettingsToUI();
    renderDictionary();
    renderHistory();
    bindEvents();

    // Muat daftar perangkat kamera yang terdeteksi
    populateCameraDevices();

    // Muat daftar suara browser untuk TTS
    if ('speechSynthesis' in window) {
      populateVoices();
      window.speechSynthesis.onvoiceschanged = populateVoices;
    }

    // Aktifkan Lucide Icons
    if (window.lucide) {
      window.lucide.createIcons();
    }

    // Sinkronisasi awal dengan backend Python (termasuk cek sesi Admin)
    await Promise.all([
      checkBackendHealth(),
      checkAdminSession(),
      syncSettingsFromBackend(),
      syncHistoryFromBackend(),
      syncKamusImagesFromBackend(),
    ]);

    // Routing awal setelah status Admin diketahui agar #dataset tetap aman
    const initialRoute = window.location.hash.replace('#', '') || 'beranda';
    navigateTo(initialRoute, false);

    // Cek status backend secara berkala (setiap 15 detik)
    state.healthTimer = setInterval(checkBackendHealth, 15000);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
