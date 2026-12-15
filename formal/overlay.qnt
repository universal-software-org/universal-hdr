// -*- mode: Bluespec; -*-
// The life of the overlays of one page and the GPU device they share (src/content/overlay.ts, gpu.ts, framepump.ts, index.ts).
// What runs between two awaits is one step. A getGPU() that finds a device resolves in microtasks, so no event (not even a device
// loss) comes between the call and the overlay's next line: that too is one step.
// Written by hand: a change to start/destroy/onDeviceLost, getGPU/releaseGPU or the idle release has to be carried over here.
module overlay {
  pure val OVERLAYS = Set(1, 2, 3)
  pure val MAX_DEVICES = 5
  pure val MAX_FRAMES_IN_FLIGHT = 2

  // Devices are numbered; 0 is "none".
  var gpu: int            // gpuState
  var promise: int        // the device gpuPromise is setting up
  var creating: Set[int]  // setups still running
  var stale: Set[int]     // setups that releaseGPU() overtook (their generation is old)
  var lost: Set[int]
  var freed: Set[int]     // destroyed by us
  var made: int           // devices requested so far

  var phase: int -> str   // none, starting, running, destroyed
  var res: int -> int     // the device of its FrameResources
  var waits: int -> int   // the setup its getGPU() waits for
  var lostOnce: int -> bool
  var visible: int -> bool
  var hidden: int -> bool // the video is at opacity 0
  var pump: int -> bool   // a video frame callback is pending
  var inFlight: int -> int

  action init = all {
    gpu' = 0, promise' = 0, creating' = Set(), stale' = Set(), lost' = Set(), freed' = Set(), made' = 0,
    phase' = OVERLAYS.mapBy(_ => "none"),
    res' = OVERLAYS.mapBy(_ => 0),
    waits' = OVERLAYS.mapBy(_ => 0),
    lostOnce' = OVERLAYS.mapBy(_ => false),
    visible' = OVERLAYS.mapBy(_ => true),
    hidden' = OVERLAYS.mapBy(_ => false),
    pump' = OVERLAYS.mapBy(_ => false),
    inFlight' = OVERLAYS.mapBy(_ => 0),
  }

  def live(o) = phase.get(o) == "starting" or phase.get(o) == "running"

  // new Overlay + start()
  action start(o) = all {
    phase.get(o) == "none",
    if (gpu != 0) all {
      phase' = phase.set(o, "running"),
      res' = res.set(o, gpu),
      pump' = pump.set(o, true),
      waits' = waits, promise' = promise, creating' = creating, made' = made,
    } else {
      val d = if (promise != 0) promise else made + 1
      all {
        d <= MAX_DEVICES,
        promise' = d,
        creating' = creating.union(Set(d)),
        made' = if (promise != 0) made else d,
        phase' = phase.set(o, "starting"),
        waits' = waits.set(o, d),
        res' = res, pump' = pump,
      }
    },
    gpu' = gpu, stale' = stale, lost' = lost, freed' = freed,
    lostOnce' = lostOnce, visible' = visible, hidden' = hidden, inFlight' = inFlight,
  }

  // createGPU() returns, or throws after the device was handed out (works = false: the WGSL does not compile, a pipeline fails):
  // getGPU() keeps the device or rejects (and destroys it), and the overlays waiting for it go on.
  action finish(d, works) = {
    val ok = works and not(stale.contains(d)) and not(lost.contains(d))
    val waiting = OVERLAYS.filter(o => live(o) and waits.get(o) == d)
    all {
      creating.contains(d),
      creating' = creating.exclude(Set(d)),
      gpu' = if (ok) d else gpu,
      promise' = if (stale.contains(d)) promise else 0,
      freed' = if (ok) freed else freed.union(Set(d)),
      phase' = OVERLAYS.mapBy(o =>
        if (waiting.contains(o)) (if (ok) "running" else "destroyed") else phase.get(o)),
      res' = OVERLAYS.mapBy(o => if (waiting.contains(o)) (if (ok) d else 0) else res.get(o)),
      waits' = OVERLAYS.mapBy(o => if (waiting.contains(o)) 0 else waits.get(o)),
      // start() arms the pump; a recovering overlay kept its own. A failed one is destroyed: video back, nothing pending.
      pump' = OVERLAYS.mapBy(o =>
        if (not(waiting.contains(o))) pump.get(o)
        else if (not(ok)) false
        else if (phase.get(o) == "starting") true
        else pump.get(o)),
      hidden' = OVERLAYS.mapBy(o => if (waiting.contains(o) and not(ok)) false else hidden.get(o)),
      stale' = stale, lost' = lost, made' = made,
      lostOnce' = lostOnce, visible' = visible, inFlight' = inFlight,
    }
  }

  // device.lost resolves. Running overlays start again on a new device, or give up the second time; starting ones are not told.
  action lose(d) = {
    val shared = d == gpu
    val hit = OVERLAYS.filter(o => shared and phase.get(o) == "running")
    val again = hit.filter(o => not(lostOnce.get(o)))
    val nextId = if (promise != 0) promise else made + 1
    all {
      d != 0,
      d == gpu or creating.contains(d),
      not(lost.contains(d)),
      again == Set() or nextId <= MAX_DEVICES,
      lost' = lost.union(Set(d)),
      gpu' = if (shared) 0 else gpu,
      promise' = if (again == Set()) (if (shared) 0 else promise) else nextId,
      creating' = if (again == Set()) creating else creating.union(Set(nextId)),
      made' = if (again == Set() or promise != 0) made else nextId,
      phase' = OVERLAYS.mapBy(o => if (hit.contains(o) and lostOnce.get(o)) "destroyed" else phase.get(o)),
      res' = OVERLAYS.mapBy(o => if (hit.contains(o)) 0 else res.get(o)),
      waits' = OVERLAYS.mapBy(o => if (again.contains(o)) nextId else waits.get(o)),
      lostOnce' = OVERLAYS.mapBy(o => lostOnce.get(o) or hit.contains(o)),
      inFlight' = OVERLAYS.mapBy(o => if (hit.contains(o)) 0 else inFlight.get(o)),
      hidden' = OVERLAYS.mapBy(o => if (hit.contains(o) and lostOnce.get(o)) false else hidden.get(o)),
      pump' = OVERLAYS.mapBy(o => if (hit.contains(o) and lostOnce.get(o)) false else pump.get(o)),
      stale' = stale, freed' = freed, visible' = visible,
    }
  }

  // Overlay.destroy(), at any moment: the video left, DRM, settings off.
  action destroy(o) = all {
    live(o),
    phase' = phase.set(o, "destroyed"),
    res' = res.set(o, 0),
    waits' = waits.set(o, 0),
    hidden' = hidden.set(o, false),
    pump' = pump.set(o, false),
    inFlight' = inFlight.set(o, 0),
    gpu' = gpu, promise' = promise, creating' = creating, stale' = stale, lost' = lost, freed' = freed, made' = made,
    lostOnce' = lostOnce, visible' = visible,
  }

  // index.ts: no overlay left for a while, or the copy shuts down.
  action release = all {
    OVERLAYS.forall(o => not(live(o))),
    gpu != 0 or promise != 0,
    freed' = if (gpu != 0) freed.union(Set(gpu)) else freed,
    stale' = if (promise != 0) stale.union(Set(promise)) else stale,
    gpu' = 0,
    promise' = 0,
    creating' = creating, lost' = lost, made' = made,
    phase' = phase, res' = res, waits' = waits, lostOnce' = lostOnce, visible' = visible, hidden' = hidden, pump' = pump,
    inFlight' = inFlight,
  }

  // A video frame is drawn and submitted (nothing is while recovering).
  action frame(o) = all {
    phase.get(o) == "running",
    pump.get(o),
    res.get(o) != 0,
    inFlight.get(o) < MAX_FRAMES_IN_FLIGHT,
    inFlight' = inFlight.set(o, inFlight.get(o) + 1),
    hidden' = hidden.set(o, true),
    gpu' = gpu, promise' = promise, creating' = creating, stale' = stale, lost' = lost, freed' = freed, made' = made,
    phase' = phase, res' = res, waits' = waits, lostOnce' = lostOnce, visible' = visible, pump' = pump,
  }

  action workDone(o) = all {
    inFlight.get(o) > 0,
    inFlight' = inFlight.set(o, inFlight.get(o) - 1),
    gpu' = gpu, promise' = promise, creating' = creating, stale' = stale, lost' = lost, freed' = freed, made' = made,
    phase' = phase, res' = res, waits' = waits, lostOnce' = lostOnce, visible' = visible, hidden' = hidden, pump' = pump,
  }

  // The IntersectionObserver, attached once the overlay runs.
  action scroll(o) = all {
    phase.get(o) == "running",
    visible' = visible.set(o, not(visible.get(o))),
    pump' = pump.set(o, not(visible.get(o))),
    gpu' = gpu, promise' = promise, creating' = creating, stale' = stale, lost' = lost, freed' = freed, made' = made,
    phase' = phase, res' = res, waits' = waits, lostOnce' = lostOnce, hidden' = hidden, inFlight' = inFlight,
  }

  action step = {
    nondet o = OVERLAYS.oneOf()
    nondet d = 1.to(MAX_DEVICES).oneOf()
    nondet works = Set(true, false).oneOf()
    any {
      start(o),
      finish(d, works),
      lose(d),
      destroy(o),
      release,
      frame(o),
      workDone(o),
      scroll(o),
    }
  }

  // A destroyed overlay holds nothing and has given the video back.
  val cleanTeardown = OVERLAYS.forall(o =>
    phase.get(o) == "destroyed" implies and { res.get(o) == 0, not(hidden.get(o)), not(pump.get(o)) })
  val inFlightBounded = OVERLAYS.forall(o => inFlight.get(o) >= 0 and inFlight.get(o) <= MAX_FRAMES_IN_FLIGHT)
  // Nothing renders on a device that was lost or given up.
  val onlyTheSharedDevice = OVERLAYS.forall(o => res.get(o) != 0 implies res.get(o) == gpu)
  // A lost device is never kept: its `lost` has already fired, so nothing would tell the overlays.
  val sharedDeviceWorks = gpu == 0 or not(lost.contains(gpu))
  // A live overlay without resources has a setup coming that will move it on.
  val neverStuck = OVERLAYS.forall(o => live(o) and res.get(o) == 0 implies creating.contains(waits.get(o)))
  val offscreenIdle = OVERLAYS.forall(o => not(visible.get(o)) implies not(pump.get(o)))
  // Every device that still works is the shared one or on its way there: any other is never destroyed.
  val noOrphanDevice = 1.to(made).forall(d =>
    freed.contains(d) or lost.contains(d) or d == gpu or creating.contains(d))
  val oneCurrentSetup = creating.filter(d => not(stale.contains(d)) and not(lost.contains(d))).size() <= 1

  val safety = and {
    cleanTeardown, inFlightBounded, onlyTheSharedDevice, sharedDeviceWorks, neverStuck, offscreenIdle, noOrphanDevice, oneCurrentSetup
  }
}
