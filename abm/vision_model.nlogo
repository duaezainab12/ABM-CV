; LeadRyze Vision - agent-based model of customers and sales representatives.
; 1 tick = 1 second; a run lasts sim-minutes * 60 ticks and starts with an empty shop.
; Arrival rate, exploring time and service time are CALIBRATED from the video (cv_output.json -> calibration.txt).
; Interest, patience and conversion are SIMULATED assumptions, never measured from video.
; Rules are mirrored in abm/sim_python.py (cross-check only).

breed [customers customer]
breed [reps rep]

customers-own [
  arrive-tick      ; tick of arrival
  explore-time     ; seconds spent exploring before joining the queue
  patience         ; seconds the customer will wait before leaving
  service-need     ; service requirement in seconds
  interest         ; interest level, uniform 0..1 (simulated)
  state            ; "exploring" -> "waiting" -> "serving" -> converted or left
  wait-start       ; tick the customer joined the queue
  service-end      ; tick the service ends
]

reps-own [
  free-at          ; tick at which the rep becomes free
  busy-ticks       ; seconds spent serving so far (workload)
  rep-served       ; customers served so far
]

globals [
  n-arrived n-joined n-abandoned n-served n-converted
  wait-sum qlen-sum qlen-max
]

;; ------------------------------------------------------------------ setup / go

to setup
  clear-all
  random-seed seed
  if use-calibration-file? [ load-calibration ]
  create-reps num-reps [
    set shape "person"
    set color green
    set free-at 0
    set busy-ticks 0
    set rep-served 0
    setxy 13 (3 * who - 1.5 * (num-reps - 1))
  ]
  reset-ticks
end

to go
  if ticks >= sim-minutes * 60 [ stop ]
  arrive
  finish-service
  start-waiting
  abandon
  assign
  let q count customers with [state = "waiting"]
  set qlen-sum qlen-sum + q
  if q > qlen-max [ set qlen-max q ]
  ask reps [
    if free-at > ticks [ set busy-ticks busy-ticks + 1 ]
    set color ifelse-value (free-at > ticks) [ red ] [ green ]
  ]
  layout
  tick
end

;; ------------------------------------------------------------------ customer behaviour

to arrive
  repeat random-poisson (arrival-rate / 60) [
    set n-arrived n-arrived + 1
    create-customers 1 [
      set shape "person"
      set color gray
      set state "exploring"
      set arrive-tick ticks
      set explore-time max (list explore-min round (random-normal explore-mean explore-sd))
      set patience max (list patience-min (random-normal patience-mean patience-sd))
      set service-need max (list service-min round (random-normal service-mean service-sd))
      set interest interest-min + random-float (interest-max - interest-min)
      setxy (random-float 24 - 12) (4 + random-float 10)
    ]
  ]
end

to start-waiting
  ask customers with [state = "exploring" and ticks - arrive-tick >= explore-time] [
    set state "waiting"
    set wait-start ticks
    set n-joined n-joined + 1
    set color blue
  ]
end

to abandon
  ask customers with [state = "waiting" and ticks - wait-start > patience] [
    set n-abandoned n-abandoned + 1
    die
  ]
end

to finish-service
  ask customers with [state = "serving" and service-end <= ticks] [
    if random-float 1 < min (list 1 (conversion-scale * (0.5 + interest))) [
      set n-converted n-converted + 1
    ]
    die
  ]
end

;; ------------------------------------------------------------------ sales representative behaviour and strategies

to assign
  loop [
    let free reps with [free-at <= ticks]
    let queue customers with [state = "waiting"]
    if not any? free or not any? queue [ stop ]
    let c pick-customer queue
    let r pick-rep free
    ask r [
      set free-at ticks + [service-need] of c
      set rep-served rep-served + 1
    ]
    set n-served n-served + 1
    set wait-sum wait-sum + (ticks - [wait-start] of c)
    ask c [
      set state "serving"
      set service-end ticks + service-need
      set color orange
      setxy 10 [ycor] of r
    ]
  ]
end

; FCFS and availability: longest waiting customer first.
; Priority: customers waiting longer than priority-wait-cap first (longest waiting), otherwise highest lead score.
; Lead score = 100 * interest (a simple rule, not machine learning).
to-report pick-customer [queue]
  if strategy = "priority" [
    let over queue with [ticks - wait-start > priority-wait-cap]
    if any? over [ report longest-waiting over ]
    let best max [lead-score] of queue
    report longest-waiting queue with [lead-score = best]
  ]
  report longest-waiting queue
end

; FCFS and priority: first free rep (lowest id). Availability: free rep with the lowest workload.
to-report pick-rep [free]
  if strategy = "availability" [
    let w min [busy-ticks] of free
    report min-one-of free with [busy-ticks = w] [who]
  ]
  report min-one-of free [who]
end

to-report lead-score
  report 100 * interest
end

to-report longest-waiting [agents]
  let t min [wait-start] of agents
  report min-one-of agents with [wait-start = t] [who]
end

;; ------------------------------------------------------------------ display

to layout
  let waiting customers with [state = "waiting"]
  if count waiting <= 120 [
    let i 0
    foreach sort-on [wait-start] waiting [ c ->
      ask c [ setxy (-14 + (i mod 20)) (-3 - floor (i / 20)) ]
      set i i + 1
    ]
  ]
end

;; ------------------------------------------------------------------ output metrics

to-report avg-wait
  report ifelse-value (n-served > 0) [ wait-sum / n-served ] [ 0 ]
end

to-report abandon-rate
  report ifelse-value (n-joined > 0) [ n-abandoned / n-joined ] [ 0 ]
end

to-report throughput-per-hr
  report n-served / (sim-minutes / 60)
end

to-report avg-queue-len
  report ifelse-value (ticks > 0) [ qlen-sum / ticks ] [ 0 ]
end

to-report max-queue-len
  report qlen-max
end

to-report workload-sd
  report ifelse-value (count reps > 1) [ standard-deviation [busy-ticks / max (list 1 ticks)] of reps ] [ 0 ]
end

to-report conversion-rate
  report ifelse-value (n-served > 0) [ n-converted / n-served ] [ 0 ]
end

;; ------------------------------------------------------------------ CV-based parameter integration and export

; Reads key=value lines written by integration/calibrate.py (from cv_output.json) and sets the parameters.
to load-calibration
  if not file-exists? calibration-file [
    user-message (word "Calibration file not found: " calibration-file "\nRun integration/calibrate.py first.")
    stop
  ]
  file-open calibration-file
  while [not file-at-end?] [
    let line file-read-line
    let p position "=" line
    if p != false [
      let key substring line 0 p
      let txt substring line (p + 1) (length line)
      if txt != "None" and txt != "" [
        let v read-from-string txt
        if key = "arrival_rate_per_min" [ set arrival-rate v ]
        if key = "explore_mean_s" [ set explore-mean v ]
        if key = "explore_sd_s" [ set explore-sd v ]
        if key = "service_mean_s" [ set service-mean v ]
        if key = "service_sd_s" [ set service-sd v ]
        if key = "staff" [ set num-reps v ]
        if key = "sim_minutes" [ set sim-minutes v ]
        if key = "patience_mean_s" [ set patience-mean v ]
        if key = "patience_sd_s" [ set patience-sd v ]
        if key = "patience_min_s" [ set patience-min v ]
        if key = "interest_min" [ set interest-min v ]
        if key = "interest_max" [ set interest-max v ]
        if key = "conversion_scale" [ set conversion-scale v ]
        if key = "priority_wait_cap_s" [ set priority-wait-cap v ]
        if key = "explore_min_s" [ set explore-min v ]
        if key = "service_min_s" [ set service-min v ]
      ]
    ]
  ]
  file-close
end

; Appends one row (parameters + results of the current run) to export-file (CSV).
to export-results
  let new? not file-exists? export-file
  file-open export-file
  if new? [
    file-print "strategy,reps,seed,arrival_rate,explore_mean,service_mean,avg_wait_s,abandon_rate,throughput_per_hr,avg_queue_len,max_queue_len,workload_sd,conversion_rate,n_served,n_joined,n_abandoned"
  ]
  file-print (word strategy "," num-reps "," seed "," arrival-rate "," explore-mean "," service-mean ","
    avg-wait "," abandon-rate "," throughput-per-hr "," avg-queue-len "," max-queue-len "," workload-sd ","
    conversion-rate "," n-served "," n-joined "," n-abandoned)
  file-close
end
@#$#@#$#@
GRAPHICS-WINDOW
250
10
690
450
-1
-1
13.0
1
10
1
1
1
0
0
0
1
-16
16
-16
16
1
1
1
ticks
30.0

BUTTON
10
10
85
43
setup
setup
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
90
10
165
43
go
go
T
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
170
10
245
43
export
export-results
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
10
48
245
81
load-calibration
load-calibration
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

CHOOSER
10
86
245
131
strategy
strategy
"fcfs" "availability" "priority"
0

SWITCH
10
136
245
169
use-calibration-file?
use-calibration-file?
1
1
-1000

INPUTBOX
10
174
245
234
calibration-file
../outputs/abm/supermarket_checkout_cam/calibration.txt
1
0
String

INPUTBOX
10
239
245
299
export-file
../outputs/abm/netlogo_gui_results.csv
1
0
String

INPUTBOX
10
304
125
364
arrival-rate
1.0
1
0
Number

INPUTBOX
130
304
245
364
explore-mean
20
1
0
Number

INPUTBOX
10
369
125
429
explore-sd
8
1
0
Number

INPUTBOX
130
369
245
429
service-mean
120
1
0
Number

INPUTBOX
10
434
125
494
service-sd
40
1
0
Number

INPUTBOX
130
434
245
494
num-reps
2
1
0
Number

INPUTBOX
10
499
125
559
sim-minutes
60
1
0
Number

INPUTBOX
130
499
245
559
seed
1
1
0
Number

INPUTBOX
10
564
125
624
patience-mean
180
1
0
Number

INPUTBOX
130
564
245
624
patience-sd
60
1
0
Number

INPUTBOX
10
629
125
689
patience-min
10
1
0
Number

INPUTBOX
130
629
245
689
interest-min
0
1
0
Number

INPUTBOX
10
694
125
754
interest-max
1
1
0
Number

INPUTBOX
130
694
245
754
conversion-scale
0.3
1
0
Number

INPUTBOX
10
759
125
819
priority-wait-cap
120
1
0
Number

INPUTBOX
130
759
245
819
explore-min
1
1
0
Number

INPUTBOX
10
824
125
884
service-min
10
1
0
Number

MONITOR
250
460
390
505
avg wait (s)
avg-wait
3
1
11

MONITOR
400
460
540
505
abandon rate
abandon-rate
3
1
11

MONITOR
550
460
690
505
queue length
count customers with [state = "waiting"]
3
1
11

MONITOR
250
515
390
560
served
n-served
3
1
11

MONITOR
400
515
540
560
converted
n-converted
3
1
11

MONITOR
550
515
690
560
avg queue
avg-queue-len
3
1
11

PLOT
700
10
1000
230
Queue length
ticks
customers waiting
0.0
10.0
0.0
10.0
true
false
"" ""
PENS
"waiting" 1.0 0 -13345367 true "" "plot count customers with [state = \"waiting\"]"
@#$#@#$#@
## WHAT IS IT?

An agent-based model of customers and sales representatives (reps) for the LeadRyze Vision project
("Visual Customer Flow Analysis and Agent-Based Sales Simulation"). 1 tick = 1 second. A run lasts
sim-minutes x 60 ticks and starts with an empty shop.

## HOW IT WORKS

Customers arrive (Poisson, arrival-rate per minute), explore for explore-time seconds, join the queue (state waiting),
wait for a rep, are served for service-need seconds, and then convert (or not) and leave. A customer whose waiting time
exceeds personal patience abandons the queue.

Strategies (chooser **strategy**):
* **fcfs** - longest waiting customer first, first free rep (lowest id)
* **availability** - longest waiting customer first, free rep with the lowest workload (busy seconds)
* **priority** - customers waiting longer than priority-wait-cap first, otherwise highest lead score (100 x interest); first free rep

CALIBRATED from the video: arrival-rate, explore-mean/sd, service-mean/sd, num-reps (staff in the video).
SIMULATED assumptions (not measured): patience (normal), interest (uniform 0..1), conversion = min(1, conversion-scale x (0.5 + interest)).
The default values shown here are only demo values, NOT measurements.

## HOW TO USE IT

1. Optional: run `python integration/calibrate.py --cv outputs/cv/<clip>/cv_output.json` to write outputs/abm/calibration.txt,
   then switch **use-calibration-file?** on (or press **load-calibration** after setup).
2. Press **setup**, then **go** (forever button). Press **export** to append the results of the run to export-file (CSV).
3. BehaviorSpace (Tools > BehaviorSpace) contains two ready experiments: **baseline_validation** (fcfs, 30 seeds) and
   **whatif_strategies** (3 strategies x 2 and 3 reps x 30 seeds). Edit the parameter values to your calibration first.

## OUTPUT METRICS

avg-wait (customers who reached service), abandon-rate (abandoned / joined queue), throughput-per-hr, avg-queue-len,
max-queue-len, workload-sd (SD of busy fraction between reps), conversion-rate (converted / served).

## CREDITS

Part of the semester project for Computer Vision and Agent-Based Modeling. Extends the final year project LeadRyze AI.
@#$#@#$#@
default
true
0
Polygon -7500403 true true 150 5 40 250 150 205 260 250

person
false
0
Circle -7500403 true true 110 5 80
Polygon -7500403 true true 105 90 120 195 90 285 105 300 135 300 150 225 165 300 195 300 210 285 180 195 195 90
Rectangle -7500403 true true 127 79 172 94
Polygon -7500403 true true 195 90 240 150 225 180 165 105
Polygon -7500403 true true 105 90 60 150 75 180 135 105
@#$#@#$#@
NetLogo 6.4.0
@#$#@#$#@
@#$#@#$#@
@#$#@#$#@
<experiments>
  <experiment name="baseline_validation" repetitions="1" runMetricsEveryStep="false">
    <setup>setup</setup>
    <go>go</go>
    <metric>avg-wait</metric>
    <metric>abandon-rate</metric>
    <metric>throughput-per-hr</metric>
    <metric>avg-queue-len</metric>
    <metric>max-queue-len</metric>
    <metric>workload-sd</metric>
    <metric>conversion-rate</metric>
    <metric>n-served</metric>
    <metric>n-joined</metric>
    <metric>n-abandoned</metric>
    <enumeratedValueSet variable="strategy"><value value="&quot;fcfs&quot;"/></enumeratedValueSet>
    <enumeratedValueSet variable="num-reps"><value value="2"/></enumeratedValueSet>
    <steppedValueSet variable="seed" first="1" step="1" last="30"/>
  </experiment>
  <experiment name="whatif_strategies" repetitions="1" runMetricsEveryStep="false">
    <setup>setup</setup>
    <go>go</go>
    <metric>avg-wait</metric>
    <metric>abandon-rate</metric>
    <metric>throughput-per-hr</metric>
    <metric>avg-queue-len</metric>
    <metric>max-queue-len</metric>
    <metric>workload-sd</metric>
    <metric>conversion-rate</metric>
    <metric>n-served</metric>
    <metric>n-joined</metric>
    <metric>n-abandoned</metric>
    <enumeratedValueSet variable="strategy"><value value="&quot;fcfs&quot;"/><value value="&quot;availability&quot;"/><value value="&quot;priority&quot;"/></enumeratedValueSet>
    <enumeratedValueSet variable="num-reps"><value value="2"/><value value="3"/></enumeratedValueSet>
    <steppedValueSet variable="seed" first="1" step="1" last="30"/>
  </experiment>
</experiments>
@#$#@#$#@
@#$#@#$#@
default
0.0
-0.2 0 0.0 1.0
0.0 1 1.0 0.0
0.2 0 0.0 1.0
link direction
true
0
Line -7500403 true 150 150 90 180
Line -7500403 true 150 150 210 180
@#$#@#$#@
0
@#$#@#$#@
