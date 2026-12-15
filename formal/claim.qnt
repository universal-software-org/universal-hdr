// -*- mode: Bluespec; -*-
// The video claim of src/content/claim.ts: installed copies of the extension share one page's DOM, and each claims a video before it
// puts an overlay on it. All copies run on the page's one thread and the ping is answered synchronously, so a claim is one atomic step.
// This is a model written by hand: a change to claim.ts, scanner.ts `consider` or Overlay `destroy` has to be carried over here.
module claim {
  pure val COPIES = Set("a", "b", "c")
  pure val VIDEOS = Set(1, 2)
  pure val NONE = "none"

  // running:   works and answers pings.
  // orphaned:  its extension is gone; it answers no more but its code still runs until the next scan shuts it down.
  // stopped:   shut down, everything cleaned up.
  // destroyed: its JS world is gone (Firefox): nothing runs, its claims and canvases stay behind.
  var status: str -> str
  // data-uhdr-owner on each video
  var owner: int -> str
  // the videos each copy has an overlay on
  var drives: str -> Set[int]

  def alive(c) = status.get(c) == "running"
  def runs(c) = status.get(c) == "running" or status.get(c) == "orphaned"
  def ownedByOther(c, v) = and { owner.get(v) != NONE, owner.get(v) != c, alive(owner.get(v)) }

  action init = all {
    status' = COPIES.mapBy(_ => "running"),
    owner' = VIDEOS.mapBy(_ => NONE),
    drives' = COPIES.mapBy(_ => Set()),
  }

  // scanner.ts consider(): claimVideo, then a new Overlay. An orphaned copy's MutationObserver still gets here.
  action claim(c, v) = all {
    runs(c),
    not(drives.get(c).contains(v)),
    not(ownedByOther(c, v)),
    owner' = owner.set(v, c),
    drives' = drives.set(c, drives.get(c).union(Set(v))),
    status' = status,
  }

  // Overlay.destroy(): the video left, the extension was switched off, or the overlay failed. releaseVideo only drops its own claim.
  action release(c, v) = all {
    runs(c),
    drives.get(c).contains(v),
    owner' = if (owner.get(v) == c) owner.set(v, NONE) else owner,
    drives' = drives.set(c, drives.get(c).exclude(Set(v))),
    status' = status,
  }

  // The extension is reloaded, disabled or removed.
  action orphan(c) = all {
    alive(c),
    status' = status.set(c, "orphaned"),
    owner' = owner,
    drives' = drives,
  }

  // An orphaned copy notices and destroys all its overlays.
  action shutdown(c) = all {
    status.get(c) == "orphaned",
    status' = status.set(c, "stopped"),
    owner' = VIDEOS.mapBy(v => if (owner.get(v) == c) NONE else owner.get(v)),
    drives' = drives.set(c, Set()),
  }

  action destroyWorld(c) = all {
    runs(c),
    status' = status.set(c, "destroyed"),
    owner' = owner,
    drives' = drives,
  }

  action step = {
    nondet c = COPIES.oneOf()
    nondet v = VIDEOS.oneOf()
    any {
      claim(c, v),
      release(c, v),
      orphan(c),
      shutdown(c),
      destroyWorld(c),
    }
  }

  // At most one working copy draws over a video.
  val oneLiveDriver = VIDEOS.forall(v => COPIES.filter(c => alive(c) and drives.get(c).contains(v)).size() <= 1)

  // A working copy's overlay is backed by its claim.
  val liveDriverOwns = COPIES.forall(c => alive(c) implies drives.get(c).forall(v => owner.get(v) == c))

  // A copy is refused only while the owner is working and really draws there: a dead or released claim blocks nobody.
  val noStaleBlock = VIDEOS.forall(v =>
    COPIES.forall(c => ownedByOther(c, v) implies and { alive(owner.get(v)), drives.get(owner.get(v)).contains(v) })
  )

  val safety = and { oneLiveDriver, liveDriverOwns, noStaleBlock }

  // Expected to be VIOLATED: until its next scan (SCAN_INTERVAL_MS) an orphaned copy still draws under the copy that took over.
  val noDoubleOverlay = VIDEOS.forall(v => COPIES.filter(c => runs(c) and drives.get(c).contains(v)).size() <= 1)
}
