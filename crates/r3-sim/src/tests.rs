//! Scripts built by hand, run in a world of a few made-up characters.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use r3_data::level::ai::{Ai, AiModel, Behavior, DsgEntry, DsgLayout, DsgType, DsgValue, Macro, Mind, Node, NodeKind, Script};
use r3_data::level::ai_names as names;
use r3_data::level::character::Transition;
use r3_data::level::memory::{FileId, Ptr};

use crate::world::{ActorInit, GameInit, Parts, StateInfo};
use crate::{Value, World};

fn ptr(n: u32) -> Ptr {
    Ptr::new(FileId::Lvl, n)
}

/// A script node with the nodes under it.
struct T(Node, Vec<T>);

fn node(kind: NodeKind, param: u32, children: Vec<T>) -> T {
    T(Node { param, ptr: None, kind, indent: 0 }, children)
}

fn index(table: &[&str], name: &str) -> u32 {
    table.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no {name} in the table")) as u32
}

fn int(i: i32) -> T {
    node(NodeKind::Constant, i as u32, vec![])
}
fn real(f: f32) -> T {
    node(NodeKind::Real, f.to_bits(), vec![])
}
fn var(i: u32) -> T {
    node(NodeKind::DsgVarRef, i, vec![])
}
fn keyword(name: &str, children: Vec<T>) -> T {
    node(NodeKind::KeyWord, index(names::KEYWORDS, name), children)
}
fn op(name: &str, children: Vec<T>) -> T {
    node(NodeKind::Operator, index(names::OPERATORS, name), children)
}
fn cond(name: &str, children: Vec<T>) -> T {
    node(NodeKind::Condition, index(names::CONDITIONS, name), children)
}
fn field(name: &str) -> T {
    node(NodeKind::Field, index(names::FIELDS, name), vec![])
}

fn func(name: &str, children: Vec<T>) -> T {
    node(NodeKind::Function, index(names::FUNCTIONS, name), children)
}
fn proc(name: &str, children: Vec<T>) -> T {
    node(NodeKind::Procedure, index(names::PROCEDURES, name), children)
}
fn meta(name: &str, children: Vec<T>) -> T {
    node(NodeKind::MetaAction, index(names::META_ACTIONS, name), children)
}
fn pointer(kind: NodeKind, p: Ptr) -> T {
    T(Node { param: 0, ptr: Some(p), kind, indent: 0 }, vec![])
}
fn set(target: T, value: T) -> T {
    op("Operator_Affect", vec![target, value])
}
/// `if (cond) { then } else { other }`
fn branch(keyword_name: &str, condition: T, then: Vec<T>, other: Option<Vec<T>>) -> Vec<T> {
    let mut v = vec![keyword(keyword_name, vec![condition]), keyword("Then", then)];
    if let Some(o) = other {
        v.push(keyword("Else", o));
    }
    v
}

fn script(statements: Vec<T>) -> Script {
    fn flatten(t: T, indent: u8, out: &mut Vec<Node>) {
        out.push(Node { indent, ..t.0 });
        for c in t.1 {
            flatten(c, indent + 1, out);
        }
    }
    let mut nodes = Vec::new();
    for s in statements {
        flatten(s, 1, &mut nodes);
    }
    Script { nodes, end: Some(NodeKind::EndTree) }
}

/// A behaviour of one script per statement list.
fn behavior(at: u32, scripts: Vec<Vec<T>>) -> Behavior {
    Behavior { at: ptr(at), scripts: scripts.into_iter().map(script).collect(), schedule: None }
}

const MODEL: u32 = 0x10;

fn model(rules: Vec<Behavior>, macros: Vec<Macro>, vars: &[DsgType]) -> AiModel {
    let entries = vars.iter().enumerate().map(|(i, ty)| DsgEntry { offset: i as u32 * 4, ty: *ty, save: 0, init: 0 }).collect();
    AiModel { at: ptr(MODEL), rules, reflexes: vec![], macros, dsg: DsgLayout { entries, defaults: vec![] }, flags: 0 }
}

fn default_value(ty: &DsgType) -> DsgValue {
    match ty {
        DsgType::Float => DsgValue::Float(0.0),
        DsgType::Boolean => DsgValue::Bool(false),
        DsgType::Perso | DsgType::Comport | DsgType::Action => DsgValue::Pointer(None),
        DsgType::Vector => DsgValue::Vector([0.0; 3]),
        _ => DsgValue::Int(0),
    }
}

/// `count` characters with minds of the same model, which starts in `first`.
fn world(model: AiModel, first: u32, count: usize, vars: &[DsgType], states: HashMap<Ptr, StateInfo>) -> World {
    let minds = (0..count)
        .map(|i| Mind { node: i, model: ptr(MODEL), rule: Some(ptr(first)), reflex: None, default_rule: None, default_reflex: None, values: vars.iter().map(default_value).collect(), initial: vec![] })
        .collect();
    let ai = Arc::new(Ai::from_parts(vec![model], minds, HashMap::new()));
    let actors = (0..count)
        .map(|i| ActorInit {
            node: i,
            spo_at: None,
            data: ptr(0x1000 + i as u32 * 0x100),
            name: format!("actor{i}"),
            model: None,
            family: None,
            transform: Mat4::from_translation(Vec3::new(i as f32 * 10.0, 0.0, 0.0)),
            state: states.keys().min().copied(),
            active: true,
            template: false,
            game: GameInit::default(),
        })
        .collect();
    World::from_parts(Parts { ai, actors, states, waypoints: HashMap::new(), graphs: HashMap::new(), spos: vec![], texts: vec![], seed: 7 })
}

fn simple(rules: Vec<Behavior>, vars: &[DsgType]) -> World {
    world(model(rules, vec![], vars), 1, 1, vars, HashMap::new())
}

fn ticks(w: &mut World, n: usize) {
    for _ in 0..n {
        w.step(1.0 / 60.0);
    }
}

fn v(w: &World, actor: usize, i: usize) -> Value {
    w.actors[actor].mind.as_ref().unwrap().vars[i].clone()
}

#[test]
fn assignments_take_the_size_of_the_variable() {
    let mut w = simple(vec![behavior(1, vec![vec![set(var(0), int(300)), set(var(1), real(2.9)), set(var(2), int(5))]])], &[DsgType::UByte, DsgType::Int, DsgType::Float]);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Int(44));
    assert_eq!(v(&w, 0, 1), Value::Int(2));
    assert_eq!(v(&w, 0, 2), Value::Float(5.0));
}

#[test]
fn if_then_else_picks_a_branch() {
    let mut body = branch("If", cond("Cond_Greater", vec![var(0), int(3)]), vec![set(var(1), int(10))], Some(vec![set(var(1), int(20))]));
    body.insert(0, set(var(0), int(5)));
    body.extend(branch("IfNot", cond("Cond_Greater", vec![var(0), int(3)]), vec![set(var(2), int(1))], None));
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int, DsgType::Int, DsgType::Int]);
    ticks(&mut w, 1);
    assert_eq!((v(&w, 0, 1), v(&w, 0, 2)), (Value::Int(10), Value::Int(0)));
}

#[test]
fn a_loop_repeats_what_is_between_its_ends() {
    let body = vec![proc("Boucle", vec![int(3)]), op("Operator_PlusAffect", vec![var(0), int(2)]), proc("FinBoucle", vec![]), op("Operator_PlusAffect", vec![var(1), int(1)])];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int, DsgType::Int]);
    ticks(&mut w, 1);
    assert_eq!((v(&w, 0, 0), v(&w, 0, 1)), (Value::Int(6), Value::Int(1)));
}

#[test]
fn every_script_of_a_behaviour_runs() {
    let mut w = simple(vec![behavior(1, vec![vec![set(var(0), int(1))], vec![set(var(1), int(2))]])], &[DsgType::Int, DsgType::Int]);
    ticks(&mut w, 1);
    assert_eq!((v(&w, 0, 0), v(&w, 0, 1)), (Value::Int(1), Value::Int(2)));
}

#[test]
fn nth_turn_conditions_are_only_looked_at_on_every_nth_turn() {
    let count = |keyword: &str, holds: bool, i: u32| branch(keyword, cond("Cond_Equal", vec![int(1), int(if holds { 1 } else { 2 })]), vec![op("Operator_PlusPlusAffect", vec![var(i)])], None);
    let body = vec![count("If4", true, 0), count("IfNot4", false, 1), count("IfNot4", true, 2), count("If4", false, 3)];
    let mut w = simple(vec![behavior(1, body)], &[DsgType::Int; 4]);
    ticks(&mut w, 16);
    let counts: Vec<Value> = (0..4).map(|i| v(&w, 0, i)).collect();
    assert_eq!(counts, [Value::Int(4), Value::Int(4), Value::Int(0), Value::Int(0)], "IfNot4 holds on every 4th turn when the condition doesn't");
}

#[test]
fn a_dot_reads_and_writes_another_characters_variables() {
    // actor 0 copies actor 1's variable 0 into its own variable 1 and sets actor 1's variable 1
    let other = pointer(NodeKind::PersoRef, ptr(0x1100));
    let other2 = pointer(NodeKind::PersoRef, ptr(0x1100));
    let body = vec![set(var(1), op("Operator_Dot", vec![other, var(0)])), set(op("Operator_Dot", vec![other2, var(1)]), int(7))];
    let vars = [DsgType::Int, DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    // actor 1 does nothing, and has a value to be read
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().vars[0] = Value::Int(42);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 1), Value::Int(42));
    assert_eq!(v(&w, 1, 1), Value::Int(7));
}

#[test]
fn ultra_acts_on_another_character_with_arguments_from_the_caller() {
    // actor0 runs `actor1.(ChangeOneCustomBit(var0, 1))`, so the bit is set on actor 1
    let other = pointer(NodeKind::PersoRef, ptr(0x1100));
    let body = vec![set(var(0), int(5)), op("Operator_Ultra", vec![other, proc("ChangeOneCustomBit", vec![var(0), int(1)])])];
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    ticks(&mut w, 1);
    // numbered from 1
    assert_eq!(w.actors[1].custom_bits, 1 << 4);
    assert_eq!(w.actors[0].custom_bits, 0);
}

#[test]
fn a_collider_message_waits_for_its_reader_and_a_higher_priority_keeps_it() {
    let other = || pointer(NodeKind::PersoRef, ptr(0x1100));
    let to_other = |p: T| op("Operator_Ultra", vec![other(), p]);
    let sender = vec![
        to_other(proc("SetColliderType", vec![int(100), int(3)])),
        to_other(proc("SetColliderReal", vec![int(100), int(1), real(2.5)])),
        // ranks lower: neither replaces nor fills the waiting message
        to_other(proc("SetColliderType", vec![int(50), int(7)])),
        to_other(proc("SetColliderReal", vec![int(50), int(1), real(9.0)])),
        to_other(proc("SetColliderActor", vec![int(100), int(0), keyword("Me", vec![])])),
    ];
    let reader = vec![
        set(var(0), cond("HitByCollider", vec![])),
        set(var(1), func("GetColliderType", vec![])),
        set(var(2), func("GetColliderReal", vec![int(1)])),
        set(var(3), func("GetColliderActor", vec![int(0)])),
        proc("ReinitCollider", vec![]),
        set(var(4), cond("HitByCollider", vec![])),
    ];
    let vars = [DsgType::Boolean, DsgType::Int, DsgType::Float, DsgType::Perso, DsgType::Boolean];
    let mut w = world(model(vec![behavior(1, vec![sender]), behavior(2, vec![reader])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    ticks(&mut w, 1);
    assert_eq!(v(&w, 1, 0), Value::Bool(true));
    assert_eq!(v(&w, 1, 1), Value::Int(3));
    assert_eq!(v(&w, 1, 2), Value::Float(2.5));
    assert_eq!(v(&w, 1, 3), Value::Ptr(Some(w.actors[0].data)));
    assert_eq!(v(&w, 1, 4), Value::Bool(false));
    assert!(w.actors[1].collider.is_none());
}

#[test]
fn hit_by_collider_auto_consumes_without_reinit_collider() {
    // Mirrors YAM_GenPasDeVis (screw-mushroom) when punched without the Vortex suit:
    // the script checks HitByCollider() and never calls ReinitCollider().
    // HitByCollider() must fire once, keep payload readable, clear priority so a
    // later lower-priority hit is accepted, and return false on subsequent ticks.
    let other = || pointer(NodeKind::PersoRef, ptr(0x1100));
    let to_other = |p: T| op("Operator_Ultra", vec![other(), p]);
    // Sender hits once on tick 1 (priority 100), does nothing on ticks 2..3,
    // and hits again on tick 4 with a lower priority (50).
    let sender_inc = vec![op("Operator_PlusPlusAffect", vec![var(0)])];
    let sender_hit1 = branch(
        "If",
        cond("Cond_Equal", vec![var(0), int(1)]),
        vec![
            to_other(proc("SetColliderReal", vec![int(100), int(0), real(4.5)])),
            to_other(proc("SetColliderType", vec![int(100), int(9)])),
        ],
        None,
    );
    let sender_hit2 = branch(
        "If",
        cond("Cond_Equal", vec![var(0), int(4)]),
        vec![to_other(proc("SetColliderType", vec![int(50), int(2)]))],
        None,
    );
    let reader = branch(
        "If",
        cond("HitByCollider", vec![]),
        vec![
            op("Operator_PlusPlusAffect", vec![var(0)]),
            set(var(1), func("GetColliderType", vec![])),
            set(var(2), func("GetColliderReal", vec![int(0)])),
        ],
        None,
    );
    let vars = [DsgType::Int, DsgType::Int, DsgType::Float];
    let mut w = world(
        model(
            vec![behavior(1, vec![sender_inc, sender_hit1, sender_hit2]), behavior(2, vec![reader])],
            vec![],
            &vars,
        ),
        1,
        2,
        &vars,
        HashMap::new(),
    );
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));

    ticks(&mut w, 1);
    assert_eq!(v(&w, 1, 0), Value::Int(1), "first hit triggers once");
    assert_eq!(v(&w, 1, 1), Value::Int(9), "GetColliderType stays readable after HitByCollider");
    assert_eq!(v(&w, 1, 2), Value::Float(4.5), "SetColliderType does not wipe prior SetColliderReal");

    ticks(&mut w, 2);
    assert_eq!(v(&w, 1, 0), Value::Int(1), "must not re-trigger without ReinitCollider");

    ticks(&mut w, 1);
    assert_eq!(v(&w, 1, 0), Value::Int(2), "lower-priority hit accepted after previous hit was consumed");
    assert_eq!(v(&w, 1, 1), Value::Int(2));
}

#[test]
fn a_changed_behaviour_chains_same_tick_unless_action_return_yields() {
    // Without SetActionReturn(1), switching rules chains directly into the new
    // rule on the same tick (Rayman3.exe 0x4df4bf / 0x4df414).
    let to_second = vec![proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))])];
    let second = || vec![op("Operator_PlusAffect", vec![var(0), int(1)])];
    let mut w = simple(vec![behavior(1, vec![to_second]), behavior(2, vec![second()])], &[DsgType::Int]);
    ticks(&mut w, 1);
    assert_eq!(w.actors[0].mind.as_ref().unwrap().rule, Some(ptr(2)));
    assert_eq!(w.actors[0].mind.as_ref().unwrap().prev_rule, Some(ptr(1)));
    assert_eq!(v(&w, 0, 0), Value::Int(1));
    ticks(&mut w, 3);
    assert_eq!(v(&w, 0, 0), Value::Int(4));

    // With SetActionReturn(1) before ChangeMyComport, the new rule yields until
    // the next tick (Rayman3.exe 0x4baa94 / 0x4df4ad).
    let to_second_yield = vec![
        proc("SetActionReturn", vec![int(1)]),
        proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]),
    ];
    let mut w2 = simple(vec![behavior(1, vec![to_second_yield]), behavior(2, vec![second()])], &[DsgType::Int]);
    ticks(&mut w2, 1);
    assert_eq!(w2.actors[0].mind.as_ref().unwrap().rule, Some(ptr(2)));
    assert_eq!(v(&w2, 0, 0), Value::Int(0));
    ticks(&mut w2, 3);
    assert_eq!(v(&w2, 0, 0), Value::Int(3));
}

#[test]
fn a_wait_goes_on_where_the_script_stopped() {
    // var0 = 1; wait 100 ms; var0 = 2; var1 counts how often the script got past the wait
    let body = vec![set(var(0), int(1)), meta("TIME_FrozenWait", vec![int(100)]), set(var(0), int(2)), op("Operator_PlusPlusAffect", vec![var(1)])];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int, DsgType::Int]);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Int(1));
    ticks(&mut w, 4);
    assert_eq!((v(&w, 0, 0), v(&w, 0, 1)), (Value::Int(1), Value::Int(0)), "still waiting after 5 ticks");
    ticks(&mut w, 2);
    assert_eq!((v(&w, 0, 0), v(&w, 0, 1)), (Value::Int(2), Value::Int(1)), "the wait is over after about 100 ms");
}

#[test]
fn a_wait_inside_a_block_and_a_macro_resumes_inside_them() {
    // macro: var1 += 1; wait 50 ms; var1 += 10
    let macro_script = script(vec![op("Operator_PlusAffect", vec![var(1), int(1)]), meta("TIME_FrozenWait", vec![int(50)]), op("Operator_PlusAffect", vec![var(1), int(10)])]);
    let macros = vec![Macro { at: ptr(0x50), script: macro_script }];
    // script: if (var0 == 0) { var0 = 1; macro(); var2 += 1 }
    let call = pointer(NodeKind::SubRoutine, ptr(0x50));
    let body = branch("If", cond("Cond_Equal", vec![var(0), int(0)]), vec![set(var(0), int(1)), call, op("Operator_PlusAffect", vec![var(2), int(1)])], None);
    let vars = [DsgType::Int, DsgType::Int, DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body])], macros, &vars), 1, 1, &vars, HashMap::new());
    ticks(&mut w, 1);
    assert_eq!((v(&w, 0, 1), v(&w, 0, 2)), (Value::Int(1), Value::Int(0)));
    // the condition is false now, so only a resume can get to the rest
    ticks(&mut w, 6);
    assert_eq!((v(&w, 0, 1), v(&w, 0, 2)), (Value::Int(11), Value::Int(1)), "{:?}", w.actors[0].mind.as_ref().unwrap().vars);
    ticks(&mut w, 30);
    assert_eq!((v(&w, 0, 1), v(&w, 0, 2)), (Value::Int(11), Value::Int(1)), "it ran once");
}

#[test]
fn an_animation_ends_and_the_script_sees_it() {
    let a = ptr(0x700);
    let b = ptr(0x704);
    let states: HashMap<_, _> = [(a, StateInfo { frames: 6.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None }), (b, StateInfo { frames: 100.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None })].into();
    // when the animation ends, go to state b and count it
    let body = branch(
        "If",
        cond("CheckActionEnd", vec![]),
        vec![proc("ChangeAction", vec![pointer(NodeKind::ActionRef, b)]), op("Operator_PlusPlusAffect", vec![var(0)])],
        None,
    );
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 1, &vars, states);
    assert_eq!(w.actors[0].state, Some(a));
    ticks(&mut w, 5);
    assert_eq!((w.actors[0].state, v(&w, 0, 0)), (Some(a), Value::Int(0)));
    ticks(&mut w, 1);
    assert_eq!((w.actors[0].state, v(&w, 0, 0)), (Some(b), Value::Int(1)));
    assert_eq!(w.actors[0].frame, 0.0);
    ticks(&mut w, 50);
    assert_eq!(v(&w, 0, 0), Value::Int(1), "state b runs 100 frames");
}

#[test]
fn the_stick_turns_the_main_character_smoothly_and_frame_rates_are_percent() {
    let a = ptr(0x700);
    let states: HashMap<_, _> = [(a, StateInfo { frames: 1000.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None })].into();
    // read the stick with a dead zone of 5 and half the turn left after 1/60 s
    let read = |turn: i32| proc("ReadAnalogJoystick", vec![int(0), real(5.0), real(1.0), real(0.0), real(0.5), int(1), int(turn), int(0)]);
    let looks = |w: &World| -w.actors[0].transform.y_axis.truncate();
    for turn in [1, 0] {
        let body = vec![read(turn), proc("FactorAnimationFrameRate", vec![real(50.0)])];
        let mut w = world(model(vec![behavior(1, vec![body])], vec![], &[]), 1, 1, &[], states.clone());
        w.main_actor = Some(0);
        // pushed fully to the right, which the camera turns into +X; it looks along −Y
        w.input.stick = [1.0, 0.0];
        w.input.world_stick = Vec3::X;
        ticks(&mut w, 1);
        if turn == 0 {
            assert!(looks(&w).dot(-Vec3::Y) > 0.999, "it doesn't turn when told not to");
            continue;
        }
        // half of the quarter turn
        let half = Vec3::new(1.0, -1.0, 0.0).normalize();
        assert!(looks(&w).dot(half) > 0.999, "looks along {}", looks(&w));
        ticks(&mut w, 60);
        assert!(looks(&w).dot(Vec3::X) > 0.999);
        // the first tick played at the full rate, the next 60 at half
        assert!((w.actors[0].frame - 31.0).abs() < 1e-3, "frame {}", w.actors[0].frame);
        // inside the dead zone it keeps looking where it does
        w.input.stick = [0.0, 0.04];
        w.input.world_stick = Vec3::Y * 0.04;
        ticks(&mut w, 10);
        assert!(looks(&w).dot(Vec3::X) > 0.999);
    }
}

#[test]
fn scripts_read_the_stick_from_where_the_character_looks_and_may_scale_it() {
    let body = vec![
        set(var(0), field("PadRotationAngle")),
        op("Operator_MulAffect", vec![field("PadGlobalVector"), real(0.25)]),
        set(var(1), field("PadGlobalVector")),
        set(var(2), func("RotateVector", vec![field("PadGlobalVector"), real(90.0), node(NodeKind::Vector, 0, vec![real(0.0), real(0.0), real(1.0)])])),
    ];
    let vars = [DsgType::Float, DsgType::Vector, DsgType::Vector];
    let mut w = simple(vec![behavior(1, vec![body])], &vars);
    w.main_actor = Some(0);
    // it looks along −Y; the stick points along +X, a quarter to the left
    w.input.stick = [1.0, 0.0];
    w.input.world_stick = Vec3::X;
    ticks(&mut w, 1);
    assert!((v(&w, 0, 0).float() - 90.0).abs() < 1e-3, "{:?}", v(&w, 0, 0));
    assert!((v(&w, 0, 1).vector() - Vec3::X * 25.0).length() < 1e-4);
    assert!((v(&w, 0, 2).vector() - Vec3::Y * 25.0).length() < 1e-4, "{:?}", v(&w, 0, 2));
    // the next tick reads the stick afresh
    ticks(&mut w, 1);
    assert!((w.pad.global - Vec3::X * 25.0).length() < 1e-4, "scaled again this tick");
    assert_eq!(w.pad.force, 100.0);
}

#[test]
fn what_is_not_simulated_is_counted_and_scripts_go_on() {
    let body = vec![proc("SetFogBlend", vec![]), set(var(0), int(9))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int]);
    ticks(&mut w, 3);
    assert_eq!(v(&w, 0, 0), Value::Int(9));
    assert_eq!(w.unimplemented[&("Procedure", "SetFogBlend")], 3);
}

#[test]
fn time_functions_follow_the_clock() {
    let body = vec![set(var(0), func("GetTime", vec![])), set(var(1), func("GetDeltaT", vec![])), set(var(2), cond("IsTimeElapsed", vec![int(0), int(100)]))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int, DsgType::Int, DsgType::Boolean]);
    ticks(&mut w, 3);
    assert_eq!(v(&w, 0, 0), Value::Int(50));
    assert_eq!(v(&w, 0, 2), Value::Bool(false));
    ticks(&mut w, 6);
    assert_eq!(v(&w, 0, 2), Value::Bool(true));
    assert!(matches!(v(&w, 0, 1), Value::Int(16 | 17)));
}

#[test]
fn many_custom_bits_change_only_the_bits_of_the_mask() {
    let body = vec![proc("ChangeManyCustomBits", vec![int(0b1100), int(0b0100)]), proc("ChangeOneCustomBit", vec![int(1), int(1)])];
    let mut w = simple(vec![behavior(1, vec![body])], &[]);
    w.actors[0].custom_bits = 0b1010;
    ticks(&mut w, 1);
    assert_eq!(w.actors[0].custom_bits, 0b0111);
}

#[test]
fn a_part_of_a_vector_can_be_assigned() {
    let body = vec![set(var(0), node(NodeKind::Vector, 0, vec![real(1.0), real(2.0), real(3.0)])), set(op(".Z", vec![var(0)]), real(9.0))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Vector]);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Vector(Vec3::new(1.0, 2.0, 9.0)));
}

#[test]
fn generated_objects_come_from_the_pool_of_their_kind() {
    // actor 0 generates one of actor 1's kind, at a place, and keeps it in var 0
    let template = pointer(NodeKind::PersoRef, ptr(0x1100));
    let at = node(NodeKind::Vector, 0, vec![real(5.0), real(6.0), real(7.0)]);
    let body = vec![set(var(0), func("GenerateObject", vec![template, at]))];
    let vars = [DsgType::Perso];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 3, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    w.actors[2].mind.as_mut().unwrap().rule = Some(ptr(2));
    // actor 2 waits in the pool (it has the same model as actor 1)
    w.actors[2].active = false;
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Ptr(Some(w.actors[2].data)));
    assert!(w.actors[2].active);
    assert_eq!(w.actors[2].position(), Vec3::new(5.0, 6.0, 7.0));
    // none is free any more
    w.actors[0].mind.as_mut().unwrap().vars[0] = Value::NOBODY;
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::NOBODY);
}

#[test]
fn copies_of_an_always_template_take_the_pools_slots() {
    // actor 0 generates copies of actor 1, a template of the always pool, every tick
    let template = pointer(NodeKind::PersoRef, ptr(0x1100));
    let body = vec![set(var(0), func("GenerateObject", vec![template, vec3(1.0, 2.0, 3.0)]))];
    let vars = [DsgType::Perso];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    w.actors[1].template = true;
    w.actors[1].active = false;
    w.always_slots = vec![ptr(0x9000), ptr(0x9080)];
    ticks(&mut w, 1);
    // a copy in the first slot, named by the slot's character
    assert_eq!(w.actors.len(), 3);
    assert_eq!(v(&w, 0, 0), Value::Ptr(Some(ptr(0x9000))));
    assert_eq!((w.actors[2].slot, w.actors[2].active, w.actors[2].position()), (Some(0), true, Vec3::new(1.0, 2.0, 3.0)));
    assert!(!w.actors[1].active, "the template itself never plays");
    ticks(&mut w, 2);
    // the second slot, then none is free
    assert_eq!(w.actors.len(), 4);
    assert_eq!(v(&w, 0, 0), Value::NOBODY);
    // a copy that ended gives its slot to the next
    w.actors[2].active = false;
    ticks(&mut w, 1);
    assert_eq!(w.actors.len(), 4);
    assert_eq!(v(&w, 0, 0), Value::Ptr(Some(ptr(0x9000))));
    assert!(w.actors[2].active);
}

#[test]
fn a_mind_sleeps_beyond_its_too_far_limit_when_bit_20_is_set() {
    let body = vec![op("Operator_PlusPlusAffect", vec![var(0)])];
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 3, &vars, HashMap::new());
    // actor 0 is the player; 1 stands 10 away with a limit of 5 and NO_AI_TOO_FAR (bit 20);
    // 2 also stands 10 away with limit 5 but without bit 20 (so its init rule runs, matching exe 0x45d8b2).
    w.main_actor = Some(0);
    for a in [1, 2] {
        w.actors[a].too_far = 5.0;
        w.actors[a].set_position(Vec3::new(10.0, 0.0, 0.0));
    }
    w.actors[1].custom_bits |= crate::world::custom_bits::NO_AI_TOO_FAR;
    ticks(&mut w, 2);
    assert_eq!([v(&w, 0, 0), v(&w, 1, 0), v(&w, 2, 0)], [Value::Int(2), Value::Int(0), Value::Int(2)]);
    // the player comes near
    w.actors[0].set_position(Vec3::new(6.0, 0.0, 0.0));
    ticks(&mut w, 1);
    assert_eq!(v(&w, 1, 0), Value::Int(1));
}

fn vec3(x: f32, y: f32, z: f32) -> T {
    node(NodeKind::Vector, 0, vec![real(x), real(y), real(z)])
}

#[test]
fn a_script_moves_turns_and_hides_an_object_of_the_level() {
    let object = ptr(0x500);
    let spo = || pointer(NodeKind::SuperObjectRef, object);
    let body = vec![
        proc("SetSPOCoordinates", vec![spo(), vec3(1.0, 2.0, 3.0)]),
        proc("RotateSPOAroundZ", vec![spo(), real(90.0)]),
        proc("SPO_ChangeFlag", vec![spo(), int(1), int(1)]),
        set(var(0), func("GetSPOCoordinates", vec![spo()])),
        set(var(1), func("GetSPOSighting", vec![spo()])),
    ];
    let m = model(vec![behavior(1, vec![body])], vec![], &[DsgType::Vector, DsgType::Vector]);
    let mut w = world(m, 1, 1, &[DsgType::Vector, DsgType::Vector], HashMap::new());
    w.spos.push(crate::Spo { node: 9, at: object, world: Mat4::IDENTITY, rest: Mat4::IDENTITY, flags: 0, version: 0, children: Vec::new() });
    w.spo_by_at.insert(object, 0);
    ticks(&mut w, 1);
    assert_eq!(w.spos[0].world.w_axis.truncate(), Vec3::new(1.0, 2.0, 3.0));
    assert!(!w.spos[0].visible());
    assert!(w.spos[0].version > 0);
    assert_eq!(v(&w, 0, 0), Value::Vector(Vec3::new(1.0, 2.0, 3.0)));
    let facing = v(&w, 0, 1).vector();
    // it looks along −Y, turned a quarter to the left
    assert!((facing - Vec3::X).length() < 1e-5, "{facing:?}");
    // what takes the object from where the level put it to where it is
    assert_eq!(w.spos[0].delta().w_axis.truncate(), Vec3::new(1.0, 2.0, 3.0));
}

#[test]
fn a_character_turns_about_its_own_axes() {
    let body = vec![proc("RotatePersoAroundZ", vec![real(90.0)]), proc("RotatePersoAroundX", vec![real(90.0)])];
    let mut w = simple(vec![behavior(1, vec![body])], &[]);
    ticks(&mut w, 1);
    let r = w.actors[0].rotation();
    // turned left, then rolled about its own X axis
    assert!((r.x_axis - Vec3::Y).length() < 1e-5, "{:?}", r.x_axis);
    assert!((r.z_axis - Vec3::X).length() < 1e-5 || (r.z_axis + Vec3::X).length() < 1e-5, "{:?}", r.z_axis);
}

fn line_graph(w: &mut World, at: Ptr) -> Vec<Ptr> {
    use r3_data::level::graph::{Arc, Graph, GraphNode};
    let wps: Vec<Ptr> = (0..4).map(|i| ptr(0x700 + i * 0x10)).collect();
    let arcs = |to: &[(usize, i32)]| to.iter().map(|&(to, weight)| Arc { to, capabilities: 0, weight }).collect::<Vec<_>>();
    let shape = [vec![(1, 1), (3, 10)], vec![(0, 1), (2, 1)], vec![(1, 1), (3, 1)], vec![(2, 1), (0, 10)]];
    let nodes = (0..4).map(|i| GraphNode { at: ptr(0x800 + i as u32 * 0x20), waypoint: Some(wps[i]), kind: 1 << i, initial_kind: 1 << i, arcs: arcs(&shape[i]) }).collect();
    w.graphs.insert(at, Graph { at: Some(at), nodes });
    wps
}

#[test]
fn the_cheapest_way_in_a_graph_is_found_and_walked_by_index() {
    let g = ptr(0x600);
    let wp = |i: u32| pointer(NodeKind::WayPointRef, ptr(0x700 + i * 0x10));
    let body = vec![
        set(var(0), func("NetworkAllocateGraphToMSWay", vec![pointer(NodeKind::GraphRef, g)])),
        set(var(1), func("ReseauCheminLePlusCourt", vec![pointer(NodeKind::GraphRef, g), wp(0), wp(3)])),
        set(var(2), func("ReseauLitDernierIndex", vec![])),
        set(var(3), func("ReseauLitWPAIndex", vec![int(2)])),
        set(var(4), func("NetworkGetTypeOfWP", vec![pointer(NodeKind::GraphRef, g), wp(2)])),
        // mode 0 adds capability bits (`Rayman3.exe` `0x4c6360`); mode 4 clears them
        proc("ChangeTypeOfWP", vec![pointer(NodeKind::GraphRef, g), wp(2), int(0b1000), int(0)]),
        set(var(5), func("NetworkGetTypeOfWP", vec![pointer(NodeKind::GraphRef, g), wp(2)])),
        proc("ChangeTypeOfWP", vec![pointer(NodeKind::GraphRef, g), wp(2), int(0b1000), int(4)]),
        set(var(6), func("NetworkGetTypeOfWP", vec![pointer(NodeKind::GraphRef, g), wp(2)])),
    ];
    let vars = [DsgType::Int, DsgType::Int, DsgType::Int, DsgType::WayPoint, DsgType::Int, DsgType::Int, DsgType::Int];
    let m = model(vec![behavior(1, vec![body])], vec![], &vars);
    let mut w = world(m, 1, 1, &vars, HashMap::new());
    let wps = line_graph(&mut w, g);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 1), Value::Int(4));
    // the way along the line (weight 3) beats the shortcut (weight 10)
    assert_eq!(v(&w, 0, 2), Value::Int(3));
    assert_eq!(v(&w, 0, 3), Value::Ptr(Some(wps[2])));
    assert_eq!(w.actors[0].way.path, wps);
    assert_eq!(v(&w, 0, 4), Value::Int(0b100));
    assert_eq!(v(&w, 0, 5), Value::Int(0b1100));
    assert_eq!(v(&w, 0, 6), Value::Int(0b100));
}

#[test]
fn an_ordered_path_follows_the_cheapest_arcs_not_the_list() {
    // a ring 0-1-2-3 whose arcs between 3 and 0 weigh 10, the others 1
    let g = ptr(0x600);
    let wp = |i: u32| pointer(NodeKind::WayPointRef, ptr(0x700 + i * 0x10));
    let path = |from: u32, circular: bool| {
        let name = if circular { "NetworkBuildOrderedPathCircular" } else { "NetworkBuildOrderedPath" };
        let vars = [DsgType::Int];
        let m = model(vec![behavior(1, vec![vec![set(var(0), func(name, vec![pointer(NodeKind::GraphRef, g), wp(from)]))]])], vec![], &vars);
        let mut w = world(m, 1, 1, &vars, HashMap::new());
        let wps = line_graph(&mut w, g);
        ticks(&mut w, 1);
        let order: Vec<usize> = w.actors[0].way.path.iter().map(|p| wps.iter().position(|w| w == p).unwrap()).collect();
        (v(&w, 0, 0), order)
    };
    // from the last node in the list it goes on along the arcs, the cheap way round
    assert_eq!(path(3, false), (Value::Int(4), vec![3, 2, 1, 0]));
    // of two arcs as cheap, the first counted on from the start
    assert_eq!(path(1, false), (Value::Int(4), vec![1, 2, 3, 0]));
    // a round way needs an arc back to the start
    assert_eq!(path(3, true), (Value::Int(4), vec![3, 2, 1, 0]));
}

#[test]
fn changing_its_rule_ends_the_rule_for_the_tick_but_changing_its_reflex_does_not() {
    let reflex = vec![proc("ChangeMyComportReflex", vec![pointer(NodeKind::ComportRef, ptr(3))]), op("Operator_PlusPlusAffect", vec![var(0)])];
    let rule = vec![proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]), op("Operator_PlusPlusAffect", vec![var(1)])];
    let after = vec![op("Operator_PlusPlusAffect", vec![var(2)])];
    let vars = [DsgType::Int, DsgType::Int, DsgType::Int];
    let mut w = simple(vec![behavior(1, vec![reflex, rule, after]), behavior(2, vec![vec![]])], &vars);
    ticks(&mut w, 1);
    let mind = w.actors[0].mind.as_ref().unwrap();
    assert_eq!((mind.rule, mind.reflex), (Some(ptr(2)), Some(ptr(3))));
    // the rule went on after the reflex changed, and stopped where it changed itself
    assert_eq!((v(&w, 0, 0), v(&w, 0, 1), v(&w, 0, 2)), (Value::Int(1), Value::Int(0), Value::Int(0)));
}

fn state(frames: f32, next: Option<Ptr>) -> StateInfo {
    StateInfo { frames, speed: 60.0, next, custom_bits: 0, mechanics: None, animation: None }
}

#[test]
fn characters_with_a_mind_follow_the_chain_of_states_too() {
    let (a, b) = (ptr(0x700), ptr(0x704));
    let states: HashMap<_, _> = [(a, state(6.0, Some(b))), (b, state(100.0, None))].into();
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![vec![]])], vec![], &vars), 1, 1, &vars, states);
    ticks(&mut w, 5);
    assert_eq!(w.actors[0].state, Some(a));
    ticks(&mut w, 1);
    assert_eq!(w.actors[0].state, Some(b), "the next state follows when the animation ends");
    ticks(&mut w, 150);
    assert_eq!(w.actors[0].state, Some(b), "a state without a next one loops");
}

#[test]
fn a_transition_goes_through_its_state_and_linked_cycles_keep_their_place() {
    let (walk, run, stop, idle) = (ptr(0x700), ptr(0x704), ptr(0x708), ptr(0x70c));
    let states: HashMap<_, _> = [(walk, state(40.0, None)), (run, state(20.0, None)), (stop, state(10.0, Some(idle))), (idle, state(30.0, None))].into();
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![vec![]])], vec![], &vars), 1, 1, &vars, states);
    let way = |target, via, linking| Transition { target, via, linking };
    w.transitions.insert(walk, Arc::from([way(run, run, 1), way(idle, stop, 0)].as_slice()));
    // halfway through the walk, running starts halfway through the run
    w.change_action(0, Some(walk));
    w.actors[0].frame = 20.0;
    w.change_action(0, Some(run));
    assert_eq!((w.actors[0].state, w.actors[0].frame), (Some(run), 10.0));
    // standing goes through stopping, which leads to standing by itself
    w.change_action(0, Some(walk));
    w.actors[0].frame = 20.0;
    w.change_action(0, Some(idle));
    assert_eq!((w.actors[0].state, w.actors[0].frame), (Some(stop), 0.0));
    ticks(&mut w, 10);
    assert_eq!(w.actors[0].state, Some(idle));
    // from a state with no way named, straight there
    w.change_action(0, Some(run));
    assert_eq!(w.actors[0].state, Some(run));
}

#[test]
fn the_helicopter_is_the_jump_action_again_and_presses_are_just_once() {
    use r3_data::level::fix::EntryAction;
    use r3_data::level::input::{Binding, Edge};
    let action = |at: u32, name: &str, binding: Binding| EntryAction { at: ptr(at), name: name.into(), name2: String::new(), keywords: vec![], binding: Some(binding) };
    let actions = [
        action(0x10, "Key_Sauter", Binding::Key(46, Edge::Pressed)),
        action(0x14, "Pad_Sauter", Binding::Pad { pad: 0, button: 14, edge: Edge::Pressed }),
        action(0x18, "Action_Sauter", Binding::Or(Box::new(Binding::Action(ptr(0x10), Edge::Pressed)), Box::new(Binding::Action(ptr(0x14), Edge::Pressed)))),
        action(0x1c, "Action_Helico", Binding::Action(ptr(0x18), Edge::Pressed)),
        action(0x20, "Jump_Pressed", Binding::Action(ptr(0x18), Edge::JustPressed)),
    ];
    let controls = crate::Controls::new(&actions);
    assert_eq!(controls.key_for("Action_Helico"), Some(46));
    let (up, mut down) = (crate::Input::default(), crate::Input::default());
    down.keys.insert(46);
    let first = controls.validated(&down, &up, &Default::default());
    assert_eq!(first, [ptr(0x10), ptr(0x18), ptr(0x1c), ptr(0x20)].into());
    let held = controls.validated(&down, &down, &first);
    assert_eq!(held, [ptr(0x10), ptr(0x18), ptr(0x1c)].into(), "just pressed holds for one tick");
    down.keys.clear();
    down.pad_buttons.insert(14);
    assert!(controls.validated(&down, &up, &held).contains(&ptr(0x1c)), "the pad's button does it too");
}

#[test]
fn the_magic_box_answers_as_the_pc_program_does() {
    let ask = |n: i32| func("PS2_MagicBox", vec![int(n), int(0), int(0)]);
    let body = vec![set(var(0), ask(1531)), set(var(1), ask(1532)), set(var(2), ask(1615)), set(var(3), ask(6002))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int; 4]);
    ticks(&mut w, 1);
    assert_eq!([v(&w, 0, 0), v(&w, 0, 1), v(&w, 0, 2), v(&w, 0, 3)], [Value::Int(1), Value::Int(0), Value::Int(1), Value::Int(0)]);
    assert!(w.unimplemented.is_empty(), "{:?}", w.unimplemented);
}

#[test]
fn sinus_and_cosinus_take_degrees() {
    let body = vec![set(var(0), func("Sinus", vec![real(90.0)])), set(var(1), func("Cosinus", vec![real(180.0)]))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Float; 2]);
    ticks(&mut w, 1);
    assert!((v(&w, 0, 0).float() - 1.0).abs() < 1e-6 && (v(&w, 0, 1).float() + 1.0).abs() < 1e-6, "{:?} {:?}", v(&w, 0, 0), v(&w, 0, 1));
}

#[test]
fn a_vector_times_a_scalar_either_way_round() {
    let xyz = || node(NodeKind::Vector, 0, vec![real(1.0), real(2.0), real(3.0)]);
    let body = vec![set(var(0), op("Operator_VectorMulScalar", vec![real(2.0), xyz()])), set(var(1), op("Operator_VectorMulScalar", vec![xyz(), real(0.5)]))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Vector; 2]);
    ticks(&mut w, 1);
    assert_eq!([v(&w, 0, 0).vector(), v(&w, 0, 1).vector()], [glam::Vec3::new(2.0, 4.0, 6.0), glam::Vec3::new(0.5, 1.0, 1.5)]);
}

/// One character of a family with the sub-animations given (frames, frames a
/// second), running `body` every tick.
fn with_sub_animations(body: Vec<T>, vars: &[DsgType], subs: &[(f32, f32)]) -> World {
    let mut w = simple(vec![behavior(1, vec![body])], vars);
    w.actors[0].family = Some("family".into());
    let infos: Vec<_> = subs
        .iter()
        .enumerate()
        .map(|(i, &(frames, speed))| crate::SubAnimInfo { animation: (0, 10 + i as u16), frames, speed, events: std::sync::Arc::from([]) })
        .collect();
    w.sub_animations.insert("family".into(), infos.into());
    w
}

#[test]
fn a_sub_animation_played_once_comes_near_its_end_and_ends() {
    // if (var1 == 0) { StartSubAnim(0, 0, 1); var1 = 1 } and what it is
    let mut body = branch("If", cond("Cond_Equal", vec![var(1), int(0)]), vec![proc("StartSubAnim", vec![int(0), int(0), int(1)]), set(var(1), int(1))], None);
    body.extend([set(var(0), cond("IsInSubAnim", vec![int(0)])), set(var(2), cond("IsSubAnimPlaying", vec![int(0)])), set(var(3), cond("IsSubAnimNearEnd", vec![int(0)]))]);
    let vars = [DsgType::Boolean, DsgType::Int, DsgType::Boolean, DsgType::Boolean];
    // 6 frames at 50 a second: 0.12 s, a little over 7 ticks
    let mut w = with_sub_animations(body, &vars, &[(6.0, 50.0)]);
    let seen = |w: &World| [v(w, 0, 0).truthy(), v(w, 0, 2).truthy(), v(w, 0, 3).truthy()];
    ticks(&mut w, 1);
    assert_eq!(seen(&w), [true, false, false], "it plays, so it is not \"playing\"");
    ticks(&mut w, 2);
    let shown = w.display_sub_animations(0, 0.0);
    assert_eq!(shown.len(), 1);
    assert_eq!((shown[0].0, shown[0].2), (10, 1.0));
    assert!((shown[0].1 - 2.0 * 50.0 / 60.0).abs() < 1e-3, "frame {}", shown[0].1);
    ticks(&mut w, 4);
    assert_eq!(seen(&w), [true, false, false]);
    ticks(&mut w, 1);
    assert_eq!(seen(&w), [true, false, true], "the next tick takes it past its end");
    ticks(&mut w, 1);
    assert_eq!(seen(&w), [false, true, false]);
    assert!(w.actors[0].sub_anims.is_empty());
}

#[test]
fn a_looping_sub_animation_keeps_its_bits_and_ends_at_the_end_of_a_round() {
    // if (var1 == 0) { StartSubAnim(0, 0, 0); WriteCBSubAnim(0, 3, 1); StartSubAnimSmooth(1, 0, 0, 6); var1 = 1 }
    // var0 = IsInSubAnim(0); var2 = TestCBSubAnim(0, 3); var3 = IsInSubAnim(1)
    // if (var1 == 2) { EndSubAnim(0); StopSubAnim(1); var1 = 3 }
    let start = vec![
        proc("StartSubAnim", vec![int(0), int(0), int(0)]),
        proc("WriteCBSubAnim", vec![int(0), int(3), int(1)]),
        proc("StartSubAnimSmooth", vec![int(1), int(0), int(0), int(6)]),
        set(var(1), int(1)),
    ];
    let mut body = branch("If", cond("Cond_Equal", vec![var(1), int(0)]), start, None);
    body.extend([set(var(0), cond("IsInSubAnim", vec![int(0)])), set(var(2), cond("TestCBSubAnim", vec![int(0), int(3)])), set(var(3), cond("IsInSubAnim", vec![int(1)]))]);
    body.extend(branch("If", cond("Cond_Equal", vec![var(1), int(2)]), vec![proc("EndSubAnim", vec![int(0)]), proc("StopSubAnim", vec![int(1)]), set(var(1), int(3))], None));
    let vars = [DsgType::Boolean, DsgType::Int, DsgType::Boolean, DsgType::Boolean];
    let mut w = with_sub_animations(body, &vars, &[(6.0, 50.0), (100.0, 60.0)]);
    ticks(&mut w, 4);
    // the smooth one has played 3 of the 6 frames it blends in over
    let shown = w.display_sub_animations(0, 0.0);
    assert_eq!(shown.iter().map(|s| s.0).collect::<Vec<_>>(), [10, 11]);
    assert!((shown[1].2 - 0.5).abs() < 1e-3, "weight {}", shown[1].2);
    ticks(&mut w, 26);
    assert!(v(&w, 0, 0).truthy() && v(&w, 0, 2).truthy() && v(&w, 0, 3).truthy(), "a loop goes on, with its bits");
    // 29 ticks of 5/6 frames: a little into its fifth round
    let frame = w.actors[0].sub_anims[0].frame;
    assert!(frame < 1.0, "frame {frame}");
    w.actors[0].mind.as_mut().unwrap().vars[1] = Value::Int(2);
    ticks(&mut w, 2);
    assert!(!v(&w, 0, 3).truthy(), "stopped at once");
    ticks(&mut w, 2);
    assert!(v(&w, 0, 0).truthy(), "ended, it still plays its round out");
    ticks(&mut w, 5);
    assert!(!v(&w, 0, 0).truthy());
}

#[test]
fn a_smooth_change_of_state_blends_from_the_old_animation() {
    let (a, b, c) = (ptr(0x700), ptr(0x704), ptr(0x708));
    let info = |animation: u16| StateInfo { frames: 100.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: Some((0, animation)) };
    let states: HashMap<_, _> = [(a, info(3)), (b, info(5)), (c, info(7))].into();
    // once: blend into b over 6 of its frames
    let body = branch(
        "If",
        cond("Cond_Equal", vec![var(0), int(0)]),
        vec![set(var(0), int(1)), proc("ChangeActionSmooth", vec![pointer(NodeKind::ActionRef, b), real(6.0)])],
        None,
    );
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 1, &vars, states);
    ticks(&mut w, 2);
    assert_eq!(w.actors[0].state, Some(b));
    let blend = w.actors[0].blend.expect("it blends");
    assert_eq!(blend.animation, 3, "from a's animation");
    let (_, _, weight) = w.display_blend(0, 0.0).unwrap();
    assert!(weight > 0.0 && weight < 1.0, "{weight}");
    ticks(&mut w, 6);
    assert_eq!(w.actors[0].blend, None, "b has taken over after 6 frames");
    // a plain change doesn't blend
    w.change_action(0, Some(c));
    assert_eq!(w.actors[0].blend, None);
}

fn actor_ref(i: u32) -> T {
    pointer(NodeKind::PersoRef, ptr(0x1000 + i * 0x100))
}

#[test]
fn the_nearest_character_has_the_bits_lies_in_range_and_is_not_left_out() {
    // actors stand at x = 0, 10, 20, 30; 2 and 3 carry custom bit 46 (bit 13
    // of the upper half, 8192 to the Extended search), 1 carries bit 3
    let body = vec![
        set(var(0), func("PersoLePlusProcheExtended", vec![int(8192)])),
        proc("SetCharacterNotResearched", vec![actor_ref(2)]),
        set(var(1), func("PersoLePlusProcheExtended", vec![int(8192)])),
        proc("ACTIndiquePlageValeur", vec![real(0.0), real(25.0)]),
        set(var(2), func("PersoLePlusProcheExtended", vec![int(8192)])),
        set(var(3), func("PersoLePlusProche", vec![int(4)])),
    ];
    let vars = [DsgType::Perso; 4];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 4, &vars, HashMap::new());
    for a in 1..4 {
        w.actors[a].mind.as_mut().unwrap().rule = Some(ptr(2));
    }
    w.actors[1].custom_bits = 1 << 2;
    w.actors[2].custom_bits = 1 << 45;
    w.actors[3].custom_bits = 1 << 45 | 1 << 2;
    ticks(&mut w, 1);
    let data = |i: u32| Value::Ptr(Some(ptr(0x1000 + i * 0x100)));
    assert_eq!(v(&w, 0, 0), data(2), "the nearest with the bit");
    assert_eq!(v(&w, 0, 1), data(3), "2 is left out");
    assert_eq!(v(&w, 0, 2), Value::NOBODY, "3 is beyond the range");
    assert_eq!(v(&w, 0, 3), data(1), "the lower bits, in range");
    // the next turn of the mind starts without the range and the left-out one
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), data(2));
}

#[test]
fn the_best_target_lies_in_the_cone_and_scores_highest() {
    // 0 looks along +X from the origin; 1 stands straight ahead at 10, 2 at
    // (5, 4), 38.7° to the side, 3 at (4, 0, 4), 45° up; all carry bit 46
    let aim = |weights: [f32; 3], direction: T, angles: Option<(f32, f32)>| {
        let mut args = vec![int(8192), real(weights[0]), real(weights[1]), real(weights[2]), direction];
        let name = match angles {
            Some((side, up)) => {
                args.extend([real(side), real(up)]);
                "CibleLaPlusProcheAvecAnglesExtended"
            }
            None => "CibleLaPlusProcheExtended",
        };
        func(name, args)
    };
    let x = || vec3(1.0, 0.0, 0.0);
    let body = vec![
        set(var(0), aim([10.0, 0.0, 0.0], x(), Some((30.0, 30.0)))),
        set(var(1), aim([0.0, 0.0, 10.0], x(), Some((60.0, 60.0)))),
        set(var(2), aim([10.0, 0.0, 0.0], x(), Some((60.0, 60.0)))),
        set(var(3), aim([0.0, 0.0, 10.0], x(), None)),
        set(var(4), aim([0.0, 0.0, 10.0], x(), Some((60.0, 30.0)))),
        set(var(5), aim([0.0, 0.0, 10.0], vec3(0.0, 0.0, 0.0), Some((60.0, 60.0)))),
        set(var(6), aim([0.0, 0.0, 10.0], vec3(-1.0, 0.0, 0.0), Some((60.0, 60.0)))),
        proc("ACTIndiquePlageValeur", vec![real(0.0), real(8.0)]),
        set(var(7), aim([10.0, 0.0, 0.0], x(), Some((60.0, 60.0)))),
    ];
    let vars = [DsgType::Perso; 8];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 4, &vars, HashMap::new());
    for (a, at) in [(1, Vec3::new(10.0, 0.0, 0.0)), (2, Vec3::new(5.0, 4.0, 0.0)), (3, Vec3::new(4.0, 0.0, 4.0))] {
        w.actors[a].mind.as_mut().unwrap().rule = Some(ptr(2));
        w.actors[a].set_position(at);
        w.actors[a].custom_bits = 1 << 45;
    }
    w.actors[0].face(Vec3::X);
    ticks(&mut w, 1);
    let data = |i: u32| Value::Ptr(Some(ptr(0x1000 + i * 0x100)));
    assert_eq!(v(&w, 0, 0), data(1), "2 and 3 lie outside 30°");
    assert_eq!(v(&w, 0, 1), data(3), "the nearest within 60°");
    assert_eq!(v(&w, 0, 2), data(1), "the nearest to the line wins over the nearer");
    assert_eq!(v(&w, 0, 3), data(1), "without angles the cone is about 26.6°");
    assert_eq!(v(&w, 0, 4), data(2), "3 lies too high for 30° up");
    assert_eq!(v(&w, 0, 5), data(3), "no direction: where it looks");
    assert_eq!(v(&w, 0, 6), Value::NOBODY, "nobody behind");
    assert_eq!(v(&w, 0, 7), data(3), "1 lies beyond the range");
}

#[test]
fn hit_points_stay_between_nothing_and_the_maximum() {
    let me = || keyword("Me", vec![]);
    let body = vec![
        proc("AddHitPoints", vec![me(), int(5)]),
        set(var(0), func("GetHitPoints", vec![me()])),
        proc("SubHitPoints", vec![me(), int(20)]),
        set(var(1), func("GetHitPoints", vec![me()])),
        proc("SetHitPoints", vec![me(), int(7)]),
        proc("AddHitPointsMax", vec![me(), int(50)]),
        set(var(2), func("GetHitPointsMax", vec![me()])),
        proc("SubHitPointsMax", vec![me(), int(15)]),
        set(var(3), func("SubAndGetHitPoints", vec![me(), int(2)])),
    ];
    let vars = [DsgType::Int; 4];
    let mut w = simple(vec![behavior(1, vec![body])], &vars);
    let a = &mut w.actors[0];
    (a.hit_points, a.hit_points_max, a.hit_points_limit) = (10, 12, 20);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Int(12), "added up to the maximum");
    assert_eq!(v(&w, 0, 1), Value::Int(0), "taken down to nothing");
    assert_eq!(v(&w, 0, 2), Value::Int(20), "the maximum goes up to its limit");
    // the maximum came down to 5 and took the hit points (7) with it
    assert_eq!(v(&w, 0, 3), Value::Int(3));
    assert_eq!(w.actors[0].hit_points_max, 5);
}

/// Zones for the tests: ZDD 1, a sphere of 3 round the middle; ZDE 1, a
/// sphere of 1.5 and type 1 round the middle, and ZDE 2, a sphere of type 2 a metre
/// up, off until a state or a script puts it on.
fn test_zones() -> crate::zones::Zones {
    use crate::zones::{Shape, ZoneSet, Zones};
    let sphere = |z: f32, radius: f32, bits: u16| Shape::Sphere { centre: Vec3::new(0.0, 0.0, z), radius, bits };
    let set = ZoneSet {
        zones: [vec![vec![sphere(0.0, 3.0, 0)]], vec![vec![sphere(0.0, 1.5, 1)], vec![sphere(1.0, 1.0, 2)]], vec![], vec![]],
        // two states: the first has ZDE 1 on, the second ZDE 2
        activations: [vec![vec![0], vec![0]], vec![vec![0], vec![1]], vec![], vec![]],
        initial: [vec![0], vec![0], vec![], vec![]],
        forced: [0; 4],
    };
    Zones::new(Arc::new(set))
}

#[test]
fn detection_and_exchange_zones_answer_the_conditions() {
    let me = || keyword("Me", vec![]);
    let body = vec![
        set(var(0), cond("CollidePersoZDDNoWithPerso", vec![me(), int(1), actor_ref(1)])),
        set(var(1), cond("CollidePersoAllZDEWithPersoTypeZDE", vec![me(), actor_ref(1), int(1)])),
        set(var(2), cond("CollidePersoTypeZDEWithPersoTypeZDE", vec![me(), int(2), actor_ref(1), int(1)])),
        proc("ForceActivationZDE", vec![int(2)]),
        set(var(3), cond("CollidePersoTypeZDEWithPersoTypeZDE", vec![me(), int(2), actor_ref(1), int(1)])),
        set(var(4), func("GetCenterZDEType", vec![me(), int(2)])),
        proc("ForceDesactivationZDE", vec![int(1)]),
        set(var(5), cond("CollidePersoAllZDEWithPersoTypeZDE", vec![me(), actor_ref(1), int(0)])),
    ];
    let vars = [DsgType::Boolean, DsgType::Boolean, DsgType::Boolean, DsgType::Boolean, DsgType::Vector, DsgType::Boolean];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    w.actors[1].set_position(Vec3::new(2.0, 0.0, 0.0));
    w.actors[0].zones = Some(test_zones());
    w.actors[1].zones = Some(test_zones());
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Bool(true), "1 stands 2 from 0, inside its detection zone");
    assert_eq!(v(&w, 0, 1), Value::Bool(true), "the spheres of 1 touch");
    assert_eq!(v(&w, 0, 2), Value::Bool(false), "the zone of type 2 is off");
    assert_eq!(v(&w, 0, 3), Value::Bool(true), "forced on, it touches");
    assert_eq!(v(&w, 0, 4), Value::Vector(Vec3::new(0.0, 0.0, 1.0)), "the middle of the zone of type 2");
    // with ZDE 1 forced off only ZDE 2 is left, a metre up: still within reach
    assert_eq!(v(&w, 0, 5), Value::Bool(true));
    // farther away nothing touches and the detection zone is empty
    w.actors[1].set_position(Vec3::new(5.0, 0.0, 0.0));
    ticks(&mut w, 1);
    assert_eq!([v(&w, 0, 0), v(&w, 0, 1), v(&w, 0, 3)], [Value::Bool(false), Value::Bool(false), Value::Bool(false)]);
}

#[test]
fn a_change_of_state_switches_the_zones_its_family_lists() {
    use r3_data::level::collision::ZoneKind;
    let (a, b, c) = (ptr(0x700), ptr(0x704), ptr(0x708));
    let states: HashMap<_, _> = [(a, state(100.0, None)), (b, state(100.0, None)), (c, state(100.0, None))].into();
    let mut w = world(model(vec![behavior(1, vec![vec![]])], vec![], &[]), 1, 1, &[], states);
    // a and b are the family's states 0 and 1; c leaves the zones as they are
    w.state_places = [(a, (0, false)), (b, (1, false)), (c, (0, true))].into();
    w.actors[0].zones = Some(test_zones());
    let on = |w: &World, z: usize| w.actors[0].zones.as_ref().unwrap().is_on(ZoneKind::Zde, z);
    w.change_action(0, Some(b));
    assert_eq!((on(&w, 0), on(&w, 1)), (false, true));
    w.change_action(0, Some(c));
    assert_eq!((on(&w, 0), on(&w, 1)), (false, true), "c keeps them");
    w.change_action(0, Some(a));
    assert_eq!((on(&w, 0), on(&w, 1)), (true, false));
}

#[test]
fn cheap_character_list_picks_up_nearest_item_and_reactivates_on_timer() {
    let setup = vec![
        set(var(0), func("CreateCheapCharacterList", vec![int(4)])),
        proc("AddCheapCharacter", vec![var(0), vec3(10.0, 0.0, 0.0)]),
        proc("AddCheapCharacter", vec![var(0), vec3(1.0, 0.0, 0.0)]),
        proc("SetCheapCharacterListMinDistance", vec![var(0), real(2.0)]),
        proc("SetCheapCharacterListTimer", vec![var(0), int(50)]),
        proc("SetCheapCharacterListMode", vec![var(0), int(1)]),
        proc("SetActionReturn", vec![int(1)]),
        proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]),
    ];
    let poll = vec![
        set(var(1), func("TestCheapCharacterList", vec![var(0), actor_ref(1)])),
        set(var(2), func("GetClosestCheapCharacter", vec![var(0)])),
        set(var(3), func("GetReactivateCheapCharacter", vec![var(0)])),
    ];
    let vars = [DsgType::Int; 4];
    let mut w = world(model(vec![behavior(1, vec![setup]), behavior(2, vec![poll]), behavior(3, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(3));
    w.actors[1].set_position(Vec3::ZERO);
    // tick 1 creates the list, tick 2 tests: actor 1 at origin picks up item 1 (at x=1)
    ticks(&mut w, 2);
    assert_eq!(v(&w, 0, 1), Value::Int(2));
    assert_eq!(v(&w, 0, 2), Value::Int(1));
    assert!(!w.cheap_lists[0].items[1].active);
    // move actor 1 away; after 50 ms (3 ticks at 60 Hz) item 1 reactivates and Test returns 1
    w.actors[1].set_position(Vec3::new(0.0, 20.0, 0.0));
    ticks(&mut w, 3);
    assert_eq!(v(&w, 0, 1), Value::Int(1));
    assert_eq!(v(&w, 0, 3), Value::Int(1));
    assert!(w.cheap_lists[0].items[1].active);
    // next tick nothing reactivates or hits
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 1), Value::Int(0));
}

#[test]
fn zdm_conditions_hands_point_and_climbing_stick_work() {
    use crate::dynamics::{Body, BodySphere, Touch};
    use r3_data::level::collision::flags as surface;

    let me = || keyword("Me", vec![]);
    let body = vec![
        set(var(0), cond("ZDMCollideWithGround", vec![int(0x0008)])),
        set(var(1), cond("IsZDMCollideWithWall", vec![int(0x0040)])),
        set(var(2), cond("IsZDMCollideWithCeiling", vec![int(0x0020)])),
        set(var(3), func("GetHandsCollidePoint", vec![])),
        set(var(4), func("LitPositionZDM", vec![int(2)])),
        set(var(5), func("LitDimensionZDM", vec![int(2)])),
        proc("SetZDMSizeSphere", vec![int(2), real(0.75)]),
        proc("FixePositionZDM", vec![me(), int(2), vec3(0.0, 0.0, 2.5)]),
        set(var(6), func("LitPositionZDM", vec![int(2)])),
        set(var(7), func("LitDimensionZDM", vec![int(2)])),
        proc("ReadAnalogJoystick", vec![int(0), real(25.0), real(1.0), real(0.0), real(0.0), int(2), int(0), int(0)]),
        set(var(8), field("PadGlobalVector")),
        set(var(9), func("GetSPO_GetCollidedSPO", vec![])),
    ];
    let vars = [
        DsgType::Boolean,
        DsgType::Boolean,
        DsgType::Boolean,
        DsgType::Vector,
        DsgType::Vector,
        DsgType::Vector,
        DsgType::Vector,
        DsgType::Vector,
        DsgType::Vector,
        DsgType::SuperObject,
    ];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 1, &vars, HashMap::new());
    w.main_actor = Some(0);
    w.spos.push(crate::Spo { node: 9, at: ptr(0x900), world: Mat4::IDENTITY, rest: Mat4::IDENTITY, flags: 0, version: 0, children: Vec::new() });
    w.actors[0].body = Some(Body {
        spheres: vec![
            BodySphere { centre: Vec3::new(0.0, 0.0, 0.8), radius: 0.8, flags: 0x4001 },
            BodySphere { centre: Vec3::new(0.0, 0.0, 2.2), radius: 0.5, flags: 0x0000 },
        ],
    });
    w.actors[0].motion.report.ground = Some(Touch {
        point: Vec3::new(1.0, 2.0, 3.0),
        normal: Vec3::Z,
        flags: surface::GRABBABLE_LEDGE,
        zdm_flags: 0x0008,
        ai_type: 0,
        mover: Some(0),
        spo: None,
        actor: None,
    });
    w.actors[0].motion.report.wall = Some(Touch {
        point: Vec3::ZERO,
        normal: -Vec3::X,
        flags: surface::CLIMBABLE_WALL,
        zdm_flags: 0,
        ai_type: 0,
        mover: None,
        spo: None,
        actor: None,
    });
    w.actors[0].motion.report.ceiling = Some(Touch {
        point: Vec3::ZERO,
        normal: -Vec3::Z,
        flags: surface::HANGABLE_CEILING,
        zdm_flags: 0,
        ai_type: 0,
        mover: None,
        spo: None,
        actor: None,
    });
    w.input.stick = [0.0, 1.0];
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Bool(true));
    assert_eq!(v(&w, 0, 1), Value::Bool(true));
    assert_eq!(v(&w, 0, 2), Value::Bool(true));
    assert_eq!(v(&w, 0, 3), Value::Vector(Vec3::new(1.0, 2.0, 3.0)));
    assert_eq!(v(&w, 0, 4), Value::Vector(Vec3::new(0.0, 0.0, 2.2)));
    assert_eq!(v(&w, 0, 5), Value::Vector(Vec3::splat(0.5)));
    assert_eq!(v(&w, 0, 6), Value::Vector(Vec3::new(0.0, 0.0, 2.5)));
    assert_eq!(v(&w, 0, 7), Value::Vector(Vec3::splat(0.75)));
    assert_eq!(v(&w, 0, 8), Value::Vector(Vec3::new(0.0, 0.0, 100.0)), "climbing mode maps stick up to +Z");
    assert_eq!(v(&w, 0, 9), Value::Ptr(Some(ptr(0x900))));
}

#[test]
fn camera_calls_move_and_orient_camera_and_save_restore_constants() {
    let body = vec![
        proc("Cam_SaveConstants", vec![]),
        proc("Cam_ChangeDistMin", vec![int(1), int(1), real(3.0)]),
        proc("Cam_ChangeDistMax", vec![int(1), int(1), real(9.0)]),
        proc("Cam_ForcePosition", vec![int(1), int(1), vec3(0.0, -10.0, 4.0)]),
        proc("Cam_ForceTarget", vec![int(1), int(1), vec3(0.0, 0.0, 2.0)]),
        proc("Cam_SetFlagNoLinearParsing", vec![int(1), int(1)]),
        proc("Cam_SetFlagNoTargetParsing", vec![int(1), int(1)]),
        proc("Cam_SetFlagNoObstacle", vec![int(1), int(1)]),
        set(var(0), cond("Cam_IsFlagForcedPosition", vec![int(1)])),
        set(var(1), func("Cam_GetDistMin", vec![int(1)])),
        proc("Cam_UpdatePosition", vec![]),
        set(var(2), func("Cam_GetCurrentTargetPosition", vec![])),
        proc("Cam_RestoreConstants", vec![]),
        set(var(3), cond("Cam_IsFlagForcedPosition", vec![int(1)])),
    ];
    let vars = [DsgType::Boolean, DsgType::Float, DsgType::Vector, DsgType::Boolean];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 1, &vars, HashMap::new());
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Bool(true));
    assert_eq!(v(&w, 0, 1), Value::Float(3.0));
    assert_eq!(v(&w, 0, 2), Value::Vector(Vec3::new(0.0, 0.0, 2.0)));
    assert_eq!(v(&w, 0, 3), Value::Bool(false), "restore clears forced position");
    assert_eq!(w.actors[0].position(), Vec3::new(0.0, -10.0, 4.0));
    let look = w.actors[0].sighting();
    assert!(look.y > 0.9 && look.z < 0.0, "looking along +Y and slightly down: {look:?}");
}

#[test]
fn camera_layer1_expires_each_tick_and_forced_or_no_visibility_skips_ray_pull() {
    // Tick 1: force target far away on layer 1 and call Cam_UpdatePosition.
    // Tick 2: only force position (no Cam_ForceTarget) — stale layer-1 forced
    // target must have expired back to layer 0 (Rayman3.exe 0x45fcd0 / 0x4f16b1).
    let mut body = branch(
        "If",
        cond("Cond_Equal", vec![var(0), int(0)]),
        vec![
            proc("Cam_ForcePosition", vec![int(1), int(1), vec3(0.0, -10.0, 4.0)]),
            proc("Cam_ForceTarget", vec![int(1), int(1), vec3(50.0, 50.0, 0.0)]),
            proc("Cam_SetFlagNoLinearParsing", vec![int(1), int(1)]),
            proc("Cam_SetFlagNoTargetParsing", vec![int(1), int(1)]),
        ],
        Some(vec![
            proc("Cam_ForcePosition", vec![int(1), int(1), vec3(0.0, -12.0, 5.0)]),
            proc("Cam_SetFlagNoLinearParsing", vec![int(1), int(1)]),
            proc("Cam_SetFlagNoTargetParsing", vec![int(1), int(1)]),
        ]),
    );
    body.push(proc("Cam_UpdatePosition", vec![]));
    body.push(op("Operator_PlusPlusAffect", vec![var(0)]));

    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 1, &vars, HashMap::new());
    w.main_actor = Some(0);
    // Put a front-facing wall at y = -5 facing +Y directly between target (0,0,1.5) and forced camera (0,-12,5).
    for (a, b, c) in [
        (Vec3::new(-5.0, -5.0, -5.0), Vec3::new(5.0, -5.0, -5.0), Vec3::new(5.0, -5.0, 10.0)),
        (Vec3::new(-5.0, -5.0, -5.0), Vec3::new(5.0, -5.0, 10.0), Vec3::new(-5.0, -5.0, 10.0)),
    ] {
        w.collision.add(crate::collide::Surface {
            a,
            b,
            c,
            normal: Vec3::Y,
            flags: 0,
            ai_type: 0,
            spo: None,
        });
    }
    ticks(&mut w, 1);
    assert_eq!(w.camera.target, Vec3::new(50.0, 50.0, 0.0));
    assert!(w.camera.forced_target_active);

    // Next tick: forced_target from tick 1 must be gone, and forced_position
    // must NOT be pulled forward to y = -5 by the intervening wall (0x4e5793).
    ticks(&mut w, 1);
    assert!(!w.camera.forced_target_active, "layer-1 Cam_ForceTarget must expire after Cam_UpdatePosition");
    assert!(w.camera.layers[1].forced_target.is_none());
    assert!(
        (w.camera.position - Vec3::new(0.0, -12.0, 5.0)).length() < 0.01,
        "forced camera position must skip obstacle ray pull-in, got {:?}",
        w.camera.position
    );
}

#[test]
fn engine_custom_bits_gate_ai_and_too_far_as_in_exe() {
    // Actor 1 runs once, increments var 0, then disables its own AI via
    // ChangeManyCustomBits(106496, 106496) (NO_ANIM | NO_MECHANICS | NO_AI) + BreakAI.
    // Even with always_active=true, it must not run a second tick.
    let self_stop = vec![
        op("Operator_PlusPlusAffect", vec![var(0)]),
        proc("ChangeManyCustomBits", vec![int(106_496), int(106_496)]),
        proc("BreakAI", vec![]),
        op("Operator_PlusPlusAffect", vec![var(0)]),
    ];
    let tick_up = vec![op("Operator_PlusPlusAffect", vec![var(0)])];
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![self_stop]), behavior(2, vec![tick_up])], vec![], &vars), 1, 4, &vars, HashMap::new());
    w.main_actor = Some(0);
    // Actor 1: always_active, runs rule 1 (stops itself on tick 1).
    w.actors[1].always_active = true;
    // Actor 2: always_active, far away (x=20, too_far=5) with NO_AI_TOO_FAR (bit 20 = 0x80000), like LAU_mLums.
    w.actors[2].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[2].always_active = true;
    w.actors[2].too_far = 5.0;
    w.actors[2].custom_bits = crate::world::custom_bits::NO_AI_TOO_FAR;
    // Actor 3: not always_active, far away (x=30, too_far=5) with ALWAYS_UPDATE (bit 21 = 0x100000), like StdCamer/ODA_Director.
    w.actors[3].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[3].too_far = 5.0;
    w.actors[3].custom_bits = crate::world::custom_bits::ALWAYS_UPDATE;

    ticks(&mut w, 4);
    assert_eq!(v(&w, 1, 0), Value::Int(1), "NO_AI + BreakAI stops actor 1 after tick 1");
    assert_eq!(v(&w, 2, 0), Value::Int(0), "NO_AI_TOO_FAR sleeps actor 2 even when always_active");
    assert_eq!(v(&w, 3, 0), Value::Int(4), "ALWAYS_UPDATE keeps actor 3 running beyond too_far");

    // Moving main_actor close to actor 2 wakes it up.
    w.actors[0].set_position(Vec3::new(18.0, 0.0, 0.0));
    ticks(&mut w, 1);
    assert_eq!(v(&w, 2, 0), Value::Int(1));
}

#[test]
fn sound_commands_themes_volumes_and_queries() {
    use crate::{SoundCategory, SoundCommand};
    let sound_ev = |id: u32| node(NodeKind::SoundEventRef, id, vec![]);
    let body = vec![
        set(var(0), cond("SND_IsEventValid", vec![sound_ev(0x000b_0000)])),
        set(var(1), cond("SND_IsEventValid", vec![keyword("NoSoundEvent", vec![])])),
        proc("SND_SendMusicRequest", vec![sound_ev(0x004b_0001)]),
        proc("SND_SendAmbianceRequest", vec![sound_ev(0x0000_00ec)]),
        proc("SND_SaveCurrentTheme", vec![]),
        proc("SND_SendMusicRequest", vec![sound_ev(0x0050_0001)]),
        proc("SND_RestoreLastTheme", vec![]),
        proc("SND_SendVoiceRequest", vec![sound_ev(0x0047_0002)]),
        set(var(2), cond("SND_IsVoicePlaying", vec![])),
        set(var(3), cond("SND_IsMusicPlaying", vec![])),
        proc("SND_SetVolumeMusic", vec![int(80)]),
        set(var(4), func("SND_GetMusicVolume", vec![])),
        proc("SND_SendSoundRequest", vec![sound_ev(0x000b_0000)]),
        proc("SND_StopVoice", vec![]),
        set(var(5), cond("SND_IsVoicePlaying", vec![])),
    ];
    let vars = [DsgType::Boolean, DsgType::Boolean, DsgType::Boolean, DsgType::Boolean, DsgType::Int, DsgType::Boolean];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &vars), 1, 1, &vars, HashMap::new());
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Bool(true), "real event ID is valid");
    assert_eq!(v(&w, 0, 1), Value::Bool(false), "NoSoundEvent is invalid");
    assert_eq!(v(&w, 0, 2), Value::Bool(true), "voice playing right after SendVoiceRequest");
    assert_eq!(v(&w, 0, 3), Value::Bool(true), "music playing after SendMusicRequest");
    assert_eq!(v(&w, 0, 4), Value::Int(80), "music volume stored on 0..127 scale");
    assert_eq!(v(&w, 0, 5), Value::Bool(false), "voice stopped by SND_StopVoice");
    assert_eq!(w.sound.current_music, Some(0x004b_0001), "RestoreLastTheme restored earlier music");
    assert_eq!(w.sound.current_ambiance, Some(0x0000_00ec));

    let cmds = w.take_sound_commands();
    assert!(cmds.iter().any(|c| matches!(c, SoundCommand::Play { category: SoundCategory::Sound, event_id: 0x000b_0000, .. })));
    assert!(cmds.iter().any(|c| matches!(c, SoundCommand::SetVolume { category: SoundCategory::Music, .. })));
    assert!(w.take_sound_commands().is_empty());
    assert!(w.unimplemented.is_empty(), "unexpected unimplemented calls: {:?}", w.unimplemented);
}

#[test]
fn step5_polish_pad_sector_body_push_modules_and_ago_handles() {
    use crate::dynamics::{mech, Body, BodySphere};
    use r3_data::level::character::Mechanics;

    let body = vec![
        set(var(0), field("PadSector")),
        proc("DeactivateChannel", vec![int(11)]),
        proc("SetModuleAbsolutePosition", vec![vec3(3.0, 4.0, 5.0), int(10), int(1)]),
        proc("LaunchAGO", vec![int(68), vec3(1.0, 2.0, 3.0), vec3(0.0, 0.0, 1.0), pointer(NodeKind::VisualMaterial, ptr(0x10)), real(1.0)]),
        set(var(1), func("AGO_GetHandle", vec![])),
        proc("AGO_ReInit", vec![var(1), int(68), vec3(9.0, 8.0, 7.0), vec3(0.0, 0.0, 1.0), pointer(NodeKind::VisualMaterial, ptr(0x10)), real(1.0)]),
    ];
    let vars = [DsgType::Int, DsgType::Int];
    let st_ptr = ptr(0x900);
    let mut st = state(100.0, None);
    st.mechanics = Some(Mechanics {
        kind: 0,
        flags: mech::COLLISION | mech::GRAVITY,
        gravity: 25.0,
        max_rebound: 0.0,
        slope_limit: 0.7,
        inertia: [0.0; 3],
        tilt_intensity: 0.0,
        tilt_inertia: 0.0,
        tilt_origin: 0.0,
        max_inertia: [10.0; 3],
    });
    let states: HashMap<_, _> = [(st_ptr, st)].into();
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, states);
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    for a in 0..2 {
        w.actors[a].state = Some(st_ptr);
        w.actors[a].body = Some(Body { spheres: vec![BodySphere { centre: Vec3::new(0.0, 0.0, 0.8), radius: 0.8, flags: 0 }] });
    }
    // Place actors 0 and 1 overlapping horizontally by 1.2 units (rsum = 1.6, dist = 0.4).
    w.actors[0].set_position(Vec3::new(0.0, 0.0, 0.0));
    w.actors[1].set_position(Vec3::new(0.4, 0.0, 0.0));
    w.input.stick = [1.0, 0.0];
    w.input.world_stick = Vec3::X;
    ticks(&mut w, 1);

    assert_eq!(v(&w, 0, 0), Value::Int(1), "stick right maps to sector 1");
    assert!(w.actors[0].hidden_channels.contains(&11), "DeactivateChannel hid channel 11");
    assert_eq!(w.actors[0].channel_overrides.get(&10).and_then(|o| o.world_position), Some(Vec3::new(3.0, 4.0, 5.0)));
    assert!(w.actors[0].position().x < 0.0 && w.actors[1].position().x > 0.4, "overlapping bodies pushed apart");
    let handle = v(&w, 0, 1).int();
    assert!(handle > 0);
    assert_eq!(w.effects.particles.len(), 1);
    assert_eq!(w.effects.particles[0].position, Vec3::new(9.0, 8.0, 7.0));
    w.effects.kill(handle);
    assert!(w.effects.particles.is_empty());
}

#[test]
fn game_flow_saves_scores_hud_texts_and_map_transitions() {
    use crate::TextAlign;
    let txt = |i: u32| node(NodeKind::TextRef, i, vec![]);
    let body = vec![
        proc("SAV2_SetValue", vec![txt(0), int(35)]),
        set(var(0), func("SAV2_GetValue", vec![txt(0)])),
        proc("SAV2_SetValueIndex", vec![txt(1), int(12), int(1)]),
        set(var(1), func("SAV2_GetValueIndex", vec![txt(1), int(12)])),
        proc("R3SetScore", vec![int(2), int(1450)]),
        proc("R3SetNbCage", vec![int(2), int(4)]),
        proc("R3SetCurrentEnvNumber", vec![int(2)]),
        set(var(2), func("R3GetScore", vec![int(2)])),
        set(var(3), func("R3GetNbCage", vec![int(2)])),
        proc("IntToText", vec![txt(2), var(2)]),
        proc("FormateTexteTime", vec![txt(3), var(3), txt(4)]),
        proc("JffTxt_SetColor", vec![int(7), int(255), int(200), int(80)]),
        proc("JffTxt_Affiche", vec![int(7), vec3(500.0, 200.0, 12.0), txt(4), real(255.0)]),
        proc("ChangeMap", vec![txt(5)]),
    ];
    let vars = [DsgType::Int; 4];
    let mut w = simple(vec![behavior(1, vec![body])], &vars);
    w.texts = vec![
        Arc::from("save current life"),
        Arc::from("global save"),
        Arc::from(""),
        Arc::from("\\jcCages: %ii °/."),
        Arc::from(""),
        Arc::from("wood_11"),
    ];
    ticks(&mut w, 1);

    assert_eq!(v(&w, 0, 0), Value::Int(35));
    assert_eq!(v(&w, 0, 1), Value::Int(1));
    assert_eq!(v(&w, 0, 2), Value::Int(1450));
    assert_eq!(v(&w, 0, 3), Value::Int(4));
    assert_eq!(w.texts[2].as_ref(), "1450");
    assert_eq!(w.game_flow.take_pending_map().as_deref(), Some("wood_11"));
    assert!(w.game_flow.save.dirty);
    let snap = w.hud_snapshot();
    assert_eq!(snap.score_level, 1450);
    assert_eq!(snap.cages_level, 4);
    assert_eq!(snap.texts.len(), 1);
    assert_eq!(snap.texts[0].text, "Cages: 4 %");
    assert_eq!(snap.texts[0].align, TextAlign::Center);
    assert_eq!(snap.texts[0].color, [255, 200, 80]);
    assert!(w.unimplemented.is_empty(), "unexpected unimplemented calls: {:?}", w.unimplemented);
}

#[test]
fn intro_10_flight_primitives_frame_length_bit_array_and_connected_wp_mode2() {
    use r3_data::level::graph::{Arc as GraphArc, Graph, GraphNode};

    let g = ptr(0x8000);
    let (wp0, wp1, wp2) = (ptr(0x8001), ptr(0x8002), ptr(0x8003));
    let body = vec![
        set(var(0), func("GetFrameLength", vec![])),
        proc("SetBooleanInArray", vec![var(1), int(122), int(1)]),
        set(var(2), func("GetBooleanInArray", vec![var(1), int(122)])),
        set(var(3), func("GetBooleanInArray", vec![var(1), int(123)])),
        // Mark wp1 from wp0 (mode 2), then mark wp2 from wp1 (mode 2):
        // bit 5 (32) must be cleared from wp1 so NetworkCloserWPOfType returns wp2.
        set(var(4), func("NetworkAffectTypeOfConnectedWP", vec![pointer(NodeKind::GraphRef, g), int(32), pointer(NodeKind::WayPointRef, wp0), int(2)])),
        set(var(4), func("NetworkAffectTypeOfConnectedWP", vec![pointer(NodeKind::GraphRef, g), int(32), pointer(NodeKind::WayPointRef, wp1), int(2)])),
        set(var(5), func("NetworkCloserWPOfType", vec![pointer(NodeKind::GraphRef, g), int(0), int(32), keyword("Nowhere", vec![]), keyword("Nowhere", vec![])])),
    ];
    let vars = [DsgType::Float, DsgType::IntegerArray, DsgType::Boolean, DsgType::Boolean, DsgType::Int, DsgType::WayPoint];
    let mut w = simple(vec![behavior(1, vec![body])], &vars);
    w.actors[0].mind.as_mut().unwrap().vars[1] = Value::Array(vec![Value::Int(0); 8]);
    w.actors[0].set_position(Vec3::new(10.0, 0.0, 0.0)); // right on top of wp1
    w.waypoints.insert(wp0, crate::Waypoint { position: Vec3::new(0.0, 0.0, 0.0), radius: 1.0, parent: None });
    w.waypoints.insert(wp1, crate::Waypoint { position: Vec3::new(10.0, 0.0, 0.0), radius: 1.0, parent: None });
    w.waypoints.insert(wp2, crate::Waypoint { position: Vec3::new(25.0, 0.0, 0.0), radius: 1.0, parent: None });
    w.graphs.insert(
        g,
        Graph {
            at: Some(g),
            nodes: vec![
                GraphNode { at: ptr(0x9000), waypoint: Some(wp0), kind: 0, initial_kind: 0, arcs: vec![GraphArc { to: 1, capabilities: 0, weight: 1 }] },
                GraphNode { at: ptr(0x9001), waypoint: Some(wp1), kind: 0, initial_kind: 0, arcs: vec![GraphArc { to: 2, capabilities: 0, weight: 1 }] },
                GraphNode { at: ptr(0x9002), waypoint: Some(wp2), kind: 0, initial_kind: 0, arcs: vec![] },
            ],
        },
    );
    ticks(&mut w, 1);

    assert!((v(&w, 0, 0).float() - 1.0 / 60.0).abs() < 1e-6, "GetFrameLength returns 1/60s");
    assert_eq!(v(&w, 0, 2), Value::Bool(true), "bit 122 set in bit-packed IntegerArray");
    assert_eq!(v(&w, 0, 3), Value::Bool(false), "bit 123 remains unset");
    assert_eq!(v(&w, 0, 5), Value::Ptr(Some(wp2)), "mode 2 cleared wp1's bit 5 so wp2 is returned");
}

#[test]
fn change_action_does_not_restart_same_state_and_hier_links_actors() {
    let st0 = ptr(0x7100);
    let body = vec![
        // Calling ChangeAction on the same state must NOT reset frame to 0.
        proc("ChangeAction", vec![pointer(NodeKind::ActionRef, st0)]),
        proc("HierSetFather", vec![pointer(NodeKind::PersoRef, ptr(0x1100))]),
        proc("HierSetPlatformType", vec![int(1)]),
        set(var(0), cond("HierIsSonOfActor", vec![pointer(NodeKind::PersoRef, ptr(0x1100))])),
        set(var(1), func("HierGetFather", vec![])),
    ];
    let vars = [DsgType::Boolean, DsgType::Perso];
    let m = model(vec![behavior(1, vec![body])], vec![], &vars);
    let mut states = HashMap::new();
    states.insert(st0, StateInfo { frames: 60.0, speed: 30.0, next: None, custom_bits: 0, mechanics: None, animation: None });
    let mut w = world(m, 1, 2, &vars, states);
    w.actors[0].state = Some(st0);
    w.actors[0].frame = 15.0;
    ticks(&mut w, 1);

    assert!(w.actors[0].frame > 15.0, "non-Force ChangeAction on same state must not reset frame (got {})", w.actors[0].frame);
    assert_eq!(v(&w, 0, 0), Value::Bool(true));
    assert_eq!(v(&w, 0, 1), Value::Ptr(Some(ptr(0x1100))));
    assert_eq!(w.actors[0].platform_type, 1);
    assert!(w.unimplemented.is_empty(), "unexpected unimplemented calls: {:?}", w.unimplemented);

    // ChangeActionForce on the same state DOES restart from frame 0.
    w.change_action_from(0, Some(st0), false, 0.0, true);
    assert_eq!(w.actors[0].frame, 0.0);
}

#[test]
fn set_module_absolute_position_relative_flag_and_smoke_burst_and_scripted_camera() {
    let body = vec![
        // Mode 0 (`is_absolute = 0`): local offset (e.g. `BEN_Glob_barrel` wiggle).
        proc("SetModuleAbsolutePosition", vec![vec3(0.05, 0.0, 0.0), int(0), int(0)]),
        // Mode 1 (`is_absolute = 1`): absolute world position (e.g. ledge grab).
        proc("SetModuleAbsolutePosition", vec![vec3(10.0, 20.0, 30.0), int(10), int(1)]),
        // Garden gnome / crate / door break smoke burst (`LaunchAGO(10026)`).
        proc("LaunchAGO", vec![int(10026), vec3(1.0, 2.0, 3.0), vec3(0.0, 1.0, 0.0), pointer(NodeKind::VisualMaterial, ptr(0x5555)), real(2.0)]),
    ];
    let mut w = simple(vec![behavior(1, vec![body])], &[]);
    w.actors[0].name = "Rayman".to_owned();
    w.main_actor = Some(0);
    ticks(&mut w, 1);

    let ov0 = w.actors[0].channel_overrides.get(&0).expect("module 0 override");
    assert_eq!(ov0.world_position, None, "mode 0 must NOT teleport bone to world origin");
    assert_eq!(ov0.local_offset, Vec3::new(0.05, 0.0, 0.0));
    assert!(ov0.propagate);

    let ov10 = w.actors[0].channel_overrides.get(&10).expect("module 10 override");
    assert_eq!(ov10.world_position, Some(Vec3::new(10.0, 20.0, 30.0)));
    assert!(ov10.propagate);

    let smoke_puffs: Vec<_> = w.effects.particles.iter().filter(|p| p.kind == 10026).collect();
    assert!(smoke_puffs.len() >= 8, "LaunchAGO(10026) should spawn a multi-puff smoke burst, got {}", smoke_puffs.len());

    // Normal gameplay forced_position on Rayman must NOT lock the player camera.
    w.camera.layers[1].forced_position = Some(Vec3::new(10.0, 10.0, 10.0));
    assert!(!w.is_camera_scripted(), "gameplay forced_position must not lock Rayman's orbit camera");

    // Cinemascope or non-Rayman auto-flight (`intro_10` Murfy) DOES use scripted camera.
    w.cinemascope = true;
    assert!(w.is_camera_scripted());
    w.cinemascope = false;
    w.actors[0].name = "NIN_m_MurfyIntro10_I1".to_owned();
    assert!(w.is_camera_scripted());
}

#[test]
fn multi_script_wait_pauses_subsequent_scripts_until_done() {
    // Regression test for multi-script behaviours like `LevelIntro_17.RULE[0]`:
    // when script[1] suspends on `TIME_FrozenWait`, script[2] must NOT run on
    // the same tick (otherwise `ChangeMyComport` in script[2] cancels everything
    // after the wait in script[1]).
    let s0 = vec![set(var(0), int(1))];
    let s1 = vec![
        node(NodeKind::MetaAction, 0, vec![int(50)]), // TIME_FrozenWait(50ms)
        set(var(1), int(42)),
    ];
    let s2 = vec![
        set(var(2), int(99)),
        proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]),
    ];
    let mut w = simple(
        vec![behavior(1, vec![s0, s1, s2]), behavior(2, vec![vec![]])],
        &[DsgType::Int, DsgType::Int, DsgType::Int],
    );
    // Tick 1 (16ms): s0 runs, s1 suspends at TIME_FrozenWait(50); s2 MUST NOT run yet.
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Int(1));
    assert_eq!(v(&w, 0, 1), Value::Int(0), "statement after wait must not run early");
    assert_eq!(v(&w, 0, 2), Value::Int(0), "script[2] must not run while script[1] is suspended");
    assert_eq!(w.actors[0].mind.as_ref().unwrap().rule, Some(ptr(1)));

    // After 50ms elapses, s1 finishes (var[1]=42) and then s2 runs (var[2]=99, switches to rule 2).
    ticks(&mut w, 4);
    assert_eq!(v(&w, 0, 1), Value::Int(42));
    assert_eq!(v(&w, 0, 2), Value::Int(99));
    assert_eq!(w.actors[0].mind.as_ref().unwrap().rule, Some(ptr(2)));
}

#[test]
fn broad_logic_primitives_lists_math_freeze_and_recursive_spo_flags() {
    let parent_spo = ptr(0x910);
    let child_spo = ptr(0x911);
    let body = vec![
        set(var(0), func("ComputeRebondVector", vec![vec3(4.0, 0.0, -4.0), vec3(0.0, 0.0, 1.0), real(0.75)])),
        set(var(1), func("VecteurPointSegment", vec![vec3(1.0, 2.0, 0.0), vec3(0.0, 0.0, 0.0), vec3(4.0, 0.0, 0.0)])),
        set(var(2), func("And", vec![int(13), int(7)])),
        set(var(3), func("TernEq", vec![int(5), int(5), real(2.5), real(-1.0)])),
        proc("SetBooleanInArray", vec![var(4), int(1), int(1)]),
        proc("SetBooleanInArray", vec![var(4), int(3), int(1)]),
        proc("SetBooleanInArray", vec![var(4), int(35), int(1)]),
        set(var(5), func("GetNumberOfBooleanInArray", vec![var(4), int(0), int(40)])),
        set(var(6), cond("IsSameSPO", vec![pointer(NodeKind::SuperObjectRef, parent_spo), pointer(NodeKind::SuperObjectRef, parent_spo)])),
        proc("SPO_ChangeFlagRecursively", vec![pointer(NodeKind::SuperObjectRef, parent_spo), int(1), int(1)]),
        proc("SortArray", vec![var(7), int(3), int(0)]),
        proc("DeletePersoAtInList", vec![var(8), int(0)]),
        set(var(9), func("GivePersoInList", vec![var(8), int(0)])),
        proc("DeletePersoFromGame", vec![actor_ref(1)]),
        proc("FreezeAnim", vec![]),
    ];
    let vars = [
        DsgType::Vector,
        DsgType::Vector,
        DsgType::Int,
        DsgType::Float,
        DsgType::IntegerArray,
        DsgType::Int,
        DsgType::Boolean,
        DsgType::FloatArray,
        DsgType::List,
        DsgType::Perso,
    ];
    let m = model(vec![behavior(1, vec![body])], vec![], &vars);
    let mut w = world(m, 1, 2, &vars, HashMap::new());
    w.actors[0].mind.as_mut().unwrap().vars[4] = Value::Array(vec![Value::Int(0); 2]);
    w.actors[0].mind.as_mut().unwrap().vars[7] = Value::Array(vec![Value::Float(9.0), Value::Float(2.0), Value::Float(5.0)]);
    let a0 = w.actors[0].data;
    let a1 = w.actors[1].data;
    w.actors[0].mind.as_mut().unwrap().vars[8] = Value::Array(vec![Value::Ptr(Some(a0)), Value::Ptr(Some(a1))]);
    w.spo_by_at.insert(parent_spo, 0);
    w.spo_by_at.insert(child_spo, 1);
    w.spos.push(crate::Spo { node: 10, at: parent_spo, world: Mat4::IDENTITY, rest: Mat4::IDENTITY, flags: 0, version: 0, children: vec![1] });
    w.spos.push(crate::Spo { node: 11, at: child_spo, world: Mat4::IDENTITY, rest: Mat4::IDENTITY, flags: 0, version: 0, children: Vec::new() });

    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Vector(Vec3::new(3.0, 0.0, 3.0)));
    assert_eq!(v(&w, 0, 1), Value::Vector(Vec3::new(0.0, -2.0, 0.0)));
    assert_eq!(v(&w, 0, 2), Value::Int(5));
    assert_eq!(v(&w, 0, 3), Value::Float(2.5));
    assert_eq!(v(&w, 0, 5), Value::Int(3));
    assert_eq!(v(&w, 0, 6), Value::Bool(true));
    assert!(!w.spos[0].visible() && !w.spos[1].visible(), "SPO_ChangeFlagRecursively must hide child SPOs too");
    assert_eq!(v(&w, 0, 7), Value::Array(vec![Value::Float(2.0), Value::Float(5.0), Value::Float(9.0)]));
    assert_eq!(v(&w, 0, 9), Value::Ptr(Some(a1)));
    assert!(!w.actors[1].active, "DeletePersoFromGame must deactivate target actor");
    assert!(w.actors[0].anim_frozen, "FreezeAnim must pause animation");
    assert!(w.unimplemented.is_empty(), "unexpected unimplemented calls: {:?}", w.unimplemented);
}

#[test]
fn lockjaw_orientation_modes_and_handling_order() {
    // 1. Test `SetFullPersoOrientationWithOffset` mode 1 = (sighting, horizon)
    //    used by `YAM_Poing.rule[2]` during LockJaw swinging, plus mode 2 with
    //    zero sighting (`SetFullPersoOrientation(vec(0,0,1), vec(0,0,0), 2)`)
    //    used when leveling upright on release.
    let body_orient = vec![
        // Mode 1: sighting = (0, -0.8, 0.6), horizon = (1, 0, 0) -> banking (+Z) must be (0, 0.6, 0.8) (up toward hook!)
        proc("SetFullPersoOrientationWithOffset", vec![vec3(0.0, -0.8, 0.6), vec3(1.0, 0.0, 0.0), int(1), vec3(0.0, 0.0, 0.0)]),
        set(var(0), func("GetPersoBanking", vec![])),
        // Mode 2 with zero sighting: levels banking back to (0, 0, 1) without losing horizontal facing.
        proc("SetFullPersoOrientation", vec![vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, 0.0), int(2)]),
        set(var(1), func("GetPersoBanking", vec![])),
        set(var(2), func("GetPersoSighting", vec![])),
    ];
    let mut w = simple(vec![behavior(1, vec![body_orient])], &[DsgType::Vector, DsgType::Vector, DsgType::Vector]);
    ticks(&mut w, 1);
    let swing_up = v(&w, 0, 0).vector();
    assert!((swing_up - Vec3::new(0.0, 0.6, 0.8)).length() < 1e-4, "mode 1 must derive banking = horizon × (-sighting), got {swing_up:?}");
    let level_up = v(&w, 0, 1).vector();
    assert!((level_up - Vec3::Z).length() < 1e-4, "mode 2 with zero sighting must level upright, got {level_up:?}");
    let level_fwd = v(&w, 0, 2).vector();
    assert!((level_fwd - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-4, "mode 2 with zero sighting must preserve horizontal sighting, got {level_fwd:?}");

    // 2. Test `IsAlreadyHandled` + `ForcePersoHandling` deferral:
    //    Actor 0 runs before non-always Actor 1. On Pass 1, IsAlreadyHandled(actor1)
    //    is false -> actor0 calls ForcePersoHandling(Me) and breaks. After actor1 runs,
    //    actor0 runs Pass 2 on the same frame and now sees IsAlreadyHandled(actor1) == true!
    let mut defer_body = branch(
        "If",
        cond("Cond_Not", vec![cond("IsAlreadyHandled", vec![actor_ref(1)])]),
        vec![
            op("Operator_PlusPlusAffect", vec![var(0)]),
            proc("ForcePersoHandling", vec![keyword("Me", vec![])]),
            proc("BreakAI", vec![]),
        ],
        None,
    );
    defer_body.push(op("Operator_PlusPlusAffect", vec![var(1)]));
    let vars = [DsgType::Int, DsgType::Int];
    let m = model(vec![behavior(1, vec![defer_body]), behavior(2, vec![vec![op("Operator_PlusPlusAffect", vec![var(0)])]])], vec![], &vars);
    let mut w2 = world(m, 1, 2, &vars, HashMap::new());
    w2.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    ticks(&mut w2, 1);
    assert_eq!(v(&w2, 0, 0), Value::Int(1), "pass 1 should see actor 1 not yet handled and defer");
    assert_eq!(v(&w2, 0, 1), Value::Int(1), "pass 2 (deferred) should run after actor 1 and see IsAlreadyHandled == true");
    assert_eq!(v(&w2, 1, 0), Value::Int(1), "actor 1 should run once");

    // 3. Always-pool actors (`slot.is_some()`, like `YAM_Poing`) run BEFORE non-always
    //    actors (like `Rayman`), matching `Rayman3.exe` (`0x451cf0` then `0x451a10`).
    w2.actors[1].slot = Some(0);
    ticks(&mut w2, 1);
    assert_eq!(v(&w2, 0, 0), Value::Int(1), "with actor 1 in always pool, actor 0 must see IsAlreadyHandled == true immediately without deferring");
    assert_eq!(v(&w2, 0, 1), Value::Int(2));
}

#[test]
fn score_popup_10027_and_combo_hud_gratificator() {
    let mat = || pointer(NodeKind::VisualMaterial, ptr(0x16b948));
    let body = vec![
        // LaunchAGO(10028) init + gameplay score add with pos.z == 0, dir.z == 1 (must NOT clear cine_combo_hud).
        proc("LaunchAGO", vec![int(10028), vec3(7.0, 8.0, 20.0), vec3(0.0, 0.0, 0.0), mat(), real(0.0)]),
        proc("LaunchAGO", vec![int(10028), vec3(7.0, 8.0, 0.0), vec3(0.0, 0.0, 1.0), mat(), real(60.0)]),
        // LaunchAGO(10027) floating score popup (must NOT emit raw sprite-sheet billboard particle).
        proc("LaunchAGO", vec![int(10027), vec3(1.0, 2.0, 3.0), vec3(1.0, 0.2, 3.0), mat(), real(60.0)]),
    ];
    let mut vars = vec![DsgType::Int; 45];
    vars[24] = DsgType::Float;
    vars[29] = DsgType::Boolean;
    let m = model(vec![behavior(1, vec![body])], vec![], &vars);
    let mut w = world(m, 1, 1, &vars, HashMap::new());
    w.actors[0].name = "YAM_GenGratificator_I1".to_owned();
    w.actors[0].model = Some("YAM_GenGratificator".to_owned());
    {
        let mv = &mut w.actors[0].mind.as_mut().unwrap().vars;
        mv[36] = Value::Int(120);   // Int_36: live level score
        mv[24] = Value::Float(40.0); // Float_24: live combo bonus
        mv[25] = Value::Int(6000);  // Int_25: 6s combo window
        mv[26] = Value::Int(0);     // Int_26: started at t=0
        mv[29] = Value::Bool(true); // Boolean_29: combo active
    }

    ticks(&mut w, 1);
    let snap = w.hud_snapshot();
    assert_eq!(snap.score_level, 120);
    assert_eq!(snap.combo_points, 40);
    assert!(snap.combo_active, "combo HUD must be active while within Int_25 window");
    assert!(snap.combo_fill > 0.95 && snap.combo_fill <= 1.0, "combo fill should start near 1.0, got {}", snap.combo_fill);
    assert!(snap.cine_combo_hud.is_some(), "LaunchAGO(10028) with pos.z==0, dir.z==1 must preserve combo hud");
    assert_eq!(snap.score_popups.len(), 1, "LaunchAGO(10027) must create a typed ScorePopup");
    assert_eq!(snap.score_popups[0].points, 60);
    assert!(snap.score_popups[0].position.z > 3.0, "ScorePopup must float upward");
    assert!(w.effects.particles.is_empty(), "LaunchAGO(10027) must NOT spawn a raw sprite-sheet ParticleEffect");
}

#[test]
fn is_sound_playing_tracks_active_voices_and_prevents_dialogue_spam() {
    let ev = || T(Node { param: 0x0047_006e, ptr: None, kind: NodeKind::SoundEventRef, indent: 0 }, vec![]);
    // Same pattern as `NIN_m_CagouCine_Intro17` and `NIK_m_MurfyIntro17`:
    // only emit the voice line if `!IsSoundPlaying(ev)`.
    let mut body = branch(
        "If",
        cond("Cond_Not", vec![func("IsSoundPlaying", vec![ev()])]),
        vec![
            proc("SND_SendVoiceRequest", vec![ev()]),
            op("Operator_PlusPlusAffect", vec![var(0)]),
        ],
        None,
    );
    body.push(set(var(1), func("IsSoundPlaying", vec![ev()])));
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int, DsgType::Boolean]);

    // Tick 1: voice starts once; same-tick IsSoundPlaying(ev) is immediately true.
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Int(1));
    assert_eq!(v(&w, 0, 1), Value::Bool(true));

    // Host reports the voice is still playing -> subsequent ticks MUST NOT re-trigger it!
    w.set_sound_playback_state(true, false, &[0x0047_006e], &[1]);
    ticks(&mut w, 5);
    assert_eq!(v(&w, 0, 0), Value::Int(1), "IsSoundPlaying must stay true while voice plays");
    assert_eq!(v(&w, 0, 1), Value::Bool(true));

    // Host reports voice finished -> next tick can trigger again.
    w.set_sound_playback_state(false, false, &[], &[]);
    ticks(&mut w, 1);
    assert_eq!(v(&w, 0, 0), Value::Int(2));
}

#[test]
fn restore_last_theme_stops_powerup_music_when_no_music_played_before() {
    use crate::sound::{SoundCategory, SoundCommand};
    let ev = |id: u32| T(Node { param: id, ptr: None, kind: NodeKind::SoundEventRef, indent: 0 }, vec![]);
    // Simulates `swamp_60` grabbing the orange Throttle Copter powerup when
    // only ambiance (no music) was active beforehand:
    // tick 1: save theme (music=None, ambiance=0x70010), stop music, start powerup theme 0x3b0038
    // tick 2: restore theme -> must emit StopCategory(Music) and clear current_music!
    let r1 = behavior(
        1,
        vec![vec![
            proc("SND_SendAmbianceRequest", vec![ev(0x0007_0010)]),
            proc("SND_SaveCurrentTheme", vec![]),
            proc("SND_StopMusic", vec![]),
            proc("SND_SendMusicRequest", vec![ev(0x003b_0038)]),
            proc("SetActionReturn", vec![int(1)]),
            proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]),
        ]],
    );
    let r2 = behavior(
        2,
        vec![vec![
            proc("SND_RestoreLastTheme", vec![]),
            proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(3))]),
        ]],
    );
    let r3 = behavior(3, vec![vec![]]);
    let mut w = simple(vec![r1, r2, r3], &[]);

    ticks(&mut w, 1);
    let _ = w.take_sound_commands();
    assert_eq!(w.sound.current_music, Some(0x003b_0038));

    ticks(&mut w, 1);
    let cmds = w.take_sound_commands();
    assert_eq!(w.sound.current_music, None, "powerup music should clear when previous music was None");
    assert!(
        cmds.iter().any(|c| matches!(c, SoundCommand::StopCategory(SoundCategory::Music))),
        "expected StopCategory(Music) in {cmds:?}"
    );
}

#[test]
fn distance_xyz_to_perso_uses_target_local_frame() {
    // Matches Rayman3.exe 0x4de100 + 0x4de010:
    // `a.(DistanceXToPerso(b))` transforms `(a.pos - b.pos)` into `b`'s local frame.
    let target_arg = || pointer(NodeKind::PersoRef, ptr(0x1100));
    let body = vec![
        set(var(0), func("DistanceXToPerso", vec![target_arg()])),
        set(var(1), func("DistanceYToPerso", vec![target_arg()])),
        set(var(2), func("DistanceZToPerso", vec![target_arg()])),
        set(var(3), func("DistanceXYToPerso", vec![target_arg()])),
        set(var(4), func("DistanceXZToPerso", vec![target_arg()])),
        set(var(5), func("DistanceYZToPerso", vec![target_arg()])),
    ];
    let vars = [DsgType::Float; 6];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    // Actor 1 (`b`, e.g. boss camera) at (0, -20, 14) facing +Y (rotated 180 deg around Z:
    // sighting = -y_axis = +Y, x_axis = -X [left], y_axis = -Y [back], z_axis = +Z [up]).
    w.actors[1].transform = Mat4::from_translation(Vec3::new(0.0, -20.0, 14.0)) * Mat4::from_rotation_z(std::f32::consts::PI);
    // Actor 0 (`a`, me) 3 units to the LEFT of `b` (-3, -8.5, 0) and rotated 90 deg;
    // `a`'s own rotation MUST NOT affect `a.(DistanceXToPerso(b))`!
    w.actors[0].transform = Mat4::from_translation(Vec3::new(-3.0, -8.5, 0.0)) * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
    ticks(&mut w, 1);

    // diff = a.pos - b.pos = (-3, +11.5, -14).
    // In `b`'s frame (x = -X, y = -Y, z = +Z): local = (+3, -11.5, -14).
    assert!((v(&w, 0, 0).float() - 3.0).abs() < 1e-4, "DistanceX = {}", v(&w, 0, 0).float());
    assert!((v(&w, 0, 1).float() - (-11.5)).abs() < 1e-4, "DistanceY = {}", v(&w, 0, 1).float());
    assert!((v(&w, 0, 2).float() - (-14.0)).abs() < 1e-4, "DistanceZ = {}", v(&w, 0, 2).float());
    assert!((v(&w, 0, 3).float() - 3.0_f32.hypot(11.5)).abs() < 1e-4);
    assert!((v(&w, 0, 4).float() - 3.0_f32.hypot(14.0)).abs() < 1e-4);
    assert!((v(&w, 0, 5).float() - 11.5_f32.hypot(14.0)).abs() < 1e-4);
}

#[test]
fn powerup_hud_zoom_slider_anim_exit_sounds_and_shock_rocket_steering() {
    use r3_data::level::character::AnimEvent;
    use crate::SoundCommand;

    let txt = |i: u32| node(NodeKind::TextRef, i, vec![]);
    let st_helico = ptr(0x9001);
    let st_idle = ptr(0x9002);
    let states: HashMap<_, _> = [
        (st_helico, StateInfo { frames: 10.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None }),
        (st_idle, StateInfo { frames: 10.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None }),
    ]
    .into();
    // Script sets up `FormateTexteTime("x%s", 1000, txt1)` and `LaunchAGO(110)` zoom slider,
    // enters helico state on tick 1, and exits to idle state on tick 2.
    let r1 = behavior(
        1,
        vec![vec![
            proc("FormateTexteTime", vec![txt(0), int(1000), txt(1)]),
            proc("JffTxt_Affiche", vec![int(5), vec3(371.0, 130.0, 6.0), txt(1), real(255.0)]),
            proc("LaunchAGO", vec![int(110), vec3(37.0, 8.6, 0.0), vec3(60.0, 14.2, 255.0), pointer(NodeKind::VisualMaterial, ptr(0x125004)), real(150.0)]),
            proc("ChangeAction", vec![pointer(NodeKind::ActionRef, st_helico)]),
            proc("SetActionReturn", vec![int(1)]),
            proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]),
        ]],
    );
    let r2 = behavior(
        2,
        vec![vec![
            proc("ChangeAction", vec![pointer(NodeKind::ActionRef, st_idle)]),
            proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(3))]),
        ]],
    );
    let r3 = behavior(3, vec![vec![]]);
    let vars = [DsgType::Int, DsgType::Int, DsgType::Int];
    let mut w = world(model(vec![r1, r2, r3], vec![], &vars), 1, 1, &vars, states);
    w.actors[0].name = "global".to_owned();
    w.actors[0].state = Some(st_idle);
    w.actors[0].action_root = Some(st_idle);
    w.actors[0].mind.as_mut().unwrap().vars = vec![Value::Int(1), Value::Int(0), Value::Int(3000)];
    w.texts = vec![Arc::from("x%s"), Arc::from("")];
    w.state_events.insert(
        st_helico,
        Arc::from([
            AnimEvent { frame: 0, channel: 32, id: 0, what: None, kind: 0xff00_0000, code: 0x000b_0000 },
            AnimEvent { frame: 0, channel: 110, id: 1, what: None, kind: 0x00ff_0000, code: 0x000b_0001 },
        ]),
    );

    ticks(&mut w, 1);
    let snap = w.hud_snapshot();
    assert_eq!(snap.powerup_kind, Some(1), "Throttle Copter powerup timer must appear in HUD");
    assert!(snap.powerup_fill > 0.9 && snap.powerup_remaining_secs > 2.8);
    assert_eq!(w.texts[1].as_ref(), "x1", "FormateTexteTime(\"x%s\", 1000) must format seconds as x1, not x1000");
    assert!(snap.sprites.iter().any(|s| s.slot == -110), "LaunchAGO(110) zoom slider bar must register");
    w.sync_first_person_zoom(5.0);
    assert_eq!(w.game_flow.texts[&5].text, "x5");
    assert!(w.game_flow.texts[&5].pos[0] > 420.0, "zoom slider indicator should move right when zoomed");

    // Tick 1 entered helico state: Play_RSb_Helico01 (0xb0000) fired, Stop_RSb_Helico01 (0xb0001) did NOT.
    let cmds1 = w.take_sound_commands();
    assert!(cmds1.iter().any(|c| matches!(c, SoundCommand::Play { event_id: 0x000b_0000, .. })));
    assert!(!cmds1.iter().any(|c| matches!(c, SoundCommand::Play { event_id: 0x000b_0001, .. })));

    // Tick 2 exited helico state to idle: Stop_RSb_Helico01 (0xb0001) MUST fire!
    ticks(&mut w, 1);
    let cmds2 = w.take_sound_commands();
    assert!(cmds2.iter().any(|c| matches!(c, SoundCommand::Play { event_id: 0x000b_0001, .. })), "exiting helico state must fire Stop_RSb_Helico01");

    // Direct non-inverted Shock Rocket mouse steering: mouse right -> turn right (-X yaw), mouse up (dy < 0) -> pitch up (+Z).
    let mut rw = simple(vec![behavior(1, vec![vec![]])], &[]);
    rw.actors.push(rw.actors[0].clone());
    rw.main_actor = Some(0);
    rw.actors[0].mind.as_mut().unwrap().vars.resize(133, Value::Int(0));
    rw.actors[0].mind.as_mut().unwrap().vars[132] = Value::Bool(true);
    rw.actors[1].model = Some("YAM_Poing".to_owned());
    rw.actors[1].active = true;
    rw.actors[1].mind.as_mut().unwrap().vars.resize(4, Value::Int(0));
    rw.actors[1].mind.as_mut().unwrap().vars[3] = Value::Int(1);
    // Rocket initially faces +Y (rotated 180 deg around Z).
    rw.actors[1].transform = Mat4::from_rotation_z(std::f32::consts::PI);
    assert_eq!(rw.shock_rocket_actor(), Some(1));
    assert!(rw.is_camera_scripted());
    assert!(!rw.is_cutscene_skippable(), "Shock Rocket must not offer cutscene skip");
    assert!(rw.steer_shock_rocket(100.0, -80.0));
    let s = rw.actors[1].sighting();
    assert!(s.x > 0.1, "mouse right (dx > 0) must steer right (+X from +Y): {s}");
    assert!(s.z > 0.1, "mouse up (dy < 0) must steer up (+Z): {s}");
}

#[test]
fn one_shot_animation_holds_end_and_cyclic_idle_chain_does_not_restart() {
    use r3_data::level::character::AnimEvent;
    use crate::SoundCommand;

    // 1. One-shot state (`next: None`, e.g. Teensie cage break or Rayman death):
    // plays frame-0 sound once, reaches end with persistent `action_ended = true`,
    // and never wraps or re-fires frame-0 sound.
    let st_break = ptr(0xa001);
    let states: HashMap<_, _> = [
        (st_break, StateInfo { frames: 4.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None }),
    ]
    .into();
    let mut w = world(model(vec![behavior(1, vec![vec![]])], vec![], &[]), 1, 1, &[], states);
    w.actors[0].state = Some(st_break);
    w.actors[0].action_root = Some(st_break);
    w.state_events.insert(
        st_break,
        Arc::from([AnimEvent { frame: 0, channel: -1, id: 0, what: None, kind: 0x0000_0000, code: 0x0007_1234 }]),
    );
    ticks(&mut w, 12);
    let plays = w
        .take_sound_commands()
        .into_iter()
        .filter(|c| matches!(c, SoundCommand::Play { event_id: 0x0007_1234, .. }))
        .count();
    assert_eq!(plays, 1, "one-shot state must only fire frame-0 sound once, never loop");
    assert!(w.actors[0].action_ended, "one-shot terminal state must keep action_ended = true");

    // 2. Cyclic idle chain (`st0 -> st1 -> st0`, like Globox) and intro->loop
    // action (`open -> hold -> hold`, like Murfy's manual `state10 -> state11`)
    // preserve `action_root` (`3DData->0x08`) across `State.next`, matching
    // `Rayman3.exe` `0x456e34`/`0x4575a0`: `IsInAction(root)` stays true,
    // non-force `ChangeAction(root)` is a no-op, and `ChangeActionForce(root)`
    // restarts the action.
    let (st0, st1, open, hold, close, via_close) = (ptr(0xa100), ptr(0xa101), ptr(0xa102), ptr(0xa103), ptr(0xa104), ptr(0xa105));
    let states2: HashMap<_, _> = [
        (st0, StateInfo { frames: 2.0, speed: 60.0, next: Some(st1), custom_bits: 0, mechanics: None, animation: None }),
        (st1, StateInfo { frames: 20.0, speed: 60.0, next: Some(st0), custom_bits: 0, mechanics: None, animation: None }),
        (open, StateInfo { frames: 2.0, speed: 60.0, next: Some(hold), custom_bits: 0, mechanics: None, animation: None }),
        (hold, StateInfo { frames: 20.0, speed: 60.0, next: Some(hold), custom_bits: 0, mechanics: None, animation: None }),
        (via_close, StateInfo { frames: 2.0, speed: 60.0, next: Some(close), custom_bits: 0, mechanics: None, animation: None }),
        (close, StateInfo { frames: 20.0, speed: 60.0, next: Some(close), custom_bits: 0, mechanics: None, animation: None }),
    ]
    .into();
    let check_is_in_open = branch(
        "If",
        cond("IsInAction", vec![pointer(NodeKind::ActionRef, open)]),
        vec![set(var(0), int(1))],
        Some(vec![set(var(0), int(0))]),
    );
    let mut w2 = world(model(vec![behavior(1, vec![check_is_in_open])], vec![], &[DsgType::Int]), 1, 1, &[DsgType::Int], states2);
    w2.transitions.insert(hold, vec![Transition { target: close, via: via_close, linking: 0 }].into());
    w2.change_action(0, Some(st0));
    ticks(&mut w2, 3);
    assert_eq!(w2.actors[0].state, Some(st1), "should have chained from st0 into st1");
    assert_eq!(w2.actors[0].action_root, Some(st0), "action_root must stay st0 across State.next");
    w2.change_action(0, Some(st0));
    assert_eq!(w2.actors[0].state, Some(st1), "non-force ChangeAction(st0) must not restart cyclic idle chain");

    w2.change_action(0, Some(open));
    ticks(&mut w2, 3);
    assert_eq!(w2.actors[0].state, Some(hold), "open should chain into hold");
    assert_eq!(w2.actors[0].action_root, Some(open), "action_root must remain open after chaining to hold");
    assert_eq!(v(&w2, 0, 0), Value::Int(1), "IsInAction(open) must stay true after open chains to hold");
    w2.change_action(0, Some(open));
    assert_eq!(w2.actors[0].state, Some(hold), "non-force ChangeAction(open) must not restart open -> hold");
    w2.change_action_from(0, Some(open), false, 0.0, true);
    assert_eq!(w2.actors[0].state, Some(open), "ChangeActionForce(open) must restart open");

    ticks(&mut w2, 3);
    assert_eq!(w2.actors[0].state, Some(hold));
    w2.change_action(0, Some(close));
    assert_eq!(w2.actors[0].state, Some(via_close), "transition plays via state first");
    assert_eq!(w2.actors[0].action_root, Some(close), "action_root records target, not via (0x4571cc)");
    ticks(&mut w2, 1);
    assert_eq!(v(&w2, 0, 0), Value::Int(0), "IsInAction(open) must turn false once ChangeAction(close) starts via_close");
}

#[test]
fn global_hp_hud_and_runtime_language_switch() {
    let mut w = simple(vec![behavior(1, vec![vec![]])], &[]);
    w.actors[0].name = "global".to_owned();
    let mut vars = vec![Value::Int(0); 62];
    vars[60] = Value::Int(24);
    vars[61] = Value::Int(40);
    w.actors[0].mind.as_mut().unwrap().vars = vars;
    let snap = w.hud_snapshot();
    assert_eq!((snap.hp, snap.hp_max), (24, 40), "HUD HP must reflect live global.vars[60]/vars[61]");

    // Runtime language switching preserves misc_texts and updates GetCurrentLanguageId.
    w.language_tables = vec![
        ("English".to_owned(), vec![Arc::from("Jump"), Arc::from("Pause")]),
        ("German".to_owned(), vec![Arc::from("Springen"), Arc::from("Pause DE")]),
    ];
    w.texts = vec![Arc::from("Jump"), Arc::from("Pause"), Arc::from("MiscKeep")];
    w.language_index = 0;
    assert!(w.set_language("German"));
    assert_eq!(w.language_index(), 1);
    assert_eq!(w.texts[0].as_ref(), "Springen");
    assert_eq!(w.texts[2].as_ref(), "MiscKeep");
}

#[test]
fn player_is_dead_and_bonus_gauge_5606() {
    let r1 = behavior(
        1,
        vec![vec![
            proc("LaunchAGO", vec![int(5606), vec3(92.0, 83.0, 0.0), vec3(47500.0, 95000.0, 0.0), pointer(NodeKind::VisualMaterial, ptr(0x109300)), real(1.0)]),
            proc("PlayerIsDead", vec![]),
            proc("SetActionReturn", vec![int(1)]),
            proc("ChangeMyComport", vec![pointer(NodeKind::ComportRef, ptr(2))]),
        ]],
    );
    let r2 = behavior(
        2,
        vec![vec![
            proc("LaunchAGO", vec![int(5606), vec3(92.0, 83.0, 0.0), vec3(0.0, 95000.0, 0.0), pointer(NodeKind::VisualMaterial, ptr(0x109300)), real(0.0)]),
            proc("PlayerIsDeadWithPlacement", vec![]),
        ]],
    );
    let mut w = simple(vec![r1, r2], &[]);
    ticks(&mut w, 1);
    assert!(w.game_flow.take_reload_requested(), "PlayerIsDead must request level reload");
    let snap = w.hud_snapshot();
    assert!((snap.bonus_gauge.unwrap_or(-1.0) - 0.5).abs() < 1e-4, "LaunchAGO(5606) must populate bonus_gauge");
    ticks(&mut w, 1);
    assert!(w.game_flow.take_reload_requested(), "PlayerIsDeadWithPlacement must request level reload");
    assert_eq!(w.hud_snapshot().bonus_gauge, None, "LaunchAGO(5606) with value 0 must clear bonus_gauge");
}

#[test]
fn set_full_perso_orientation_mode_2_levels_pitched_swimmer_and_boss_cameras() {
    // Mode 2 (`banking` primary, `sighting` projected perpendicular) must
    // pitch a swimmer down when banking tilts forward AND level Rayman back
    // to horizontal from a steep nose-down / loop-the-loop attitude.
    let body = vec![
        proc(
            "SetFullPersoOrientation",
            vec![
                func("TemporalVectorCombination", vec![func("GetPersoBanking", vec![]), real(0.85), vec3(0.0, 0.0, 1.0)]),
                func("GetPersoSighting", vec![]),
                int(2),
            ],
        ),
    ];
    let mut w = simple(vec![behavior(1, vec![body])], &[]);
    w.actors[0].name = "Rayman".to_owned();
    w.main_actor = Some(0);
    // Start pitched straight nose-down (-85 deg, like after repeated underwater
    // loop-the-loops when mode 2 was broken).
    let pitch = (-85.0_f32).to_radians();
    let sighting = Vec3::new(pitch.cos(), 0.0, pitch.sin());
    let y = -sighting;
    let banking = Vec3::new(-pitch.sin(), 0.0, pitch.cos());
    let x = y.cross(banking).normalize();
    w.actors[0].transform = glam::Mat4::from_mat3(glam::Mat3::from_cols(x, y, x.cross(y)));

    ticks(&mut w, 40);
    let after_sight = w.actors[0].sighting();
    let after_bank = w.actors[0].rotation().z_axis;
    assert!(after_bank.z > 0.99, "mode 2 must level banking back to +Z (got {after_bank})");
    assert!(after_sight.z.abs() < 0.05, "mode 2 must pitch sighting back to horizontal (got {after_sight})");
    assert!(after_sight.x > 0.95, "horizontal facing direction must be preserved (got {after_sight})");

    // Boss camera detection: bespoke `StdCam.rule[1]` (UByte_64 == 17) and
    // `Boolean_29 && Boolean_30` override activate scripted camera without
    // marking playable bossfights as cutscene-skippable.
    let mut cam_actor = w.actors[0].clone();
    cam_actor.name = "StdCamer".to_owned();
    cam_actor.data = ptr(0x200);
    let mut cam_vars = vec![Value::Int(0); 70];
    cam_vars[64] = Value::Int(17);
    cam_actor.mind.as_mut().unwrap().vars = cam_vars;
    w.actors.push(cam_actor);
    w.by_data.insert(ptr(0x200), 1);
    w.camera.updated = true;
    w.camera.forced_position_active = true;
    w.camera.forced_target_active = true;
    assert!(w.is_boss_camera_active(), "StdCam.rule[1] forced camera must be recognized as boss camera");
    assert!(w.is_camera_scripted(), "boss camera must drive viewport");
    assert!(!w.is_cutscene_skippable(), "playable bossfight must NOT show cutscene skip prompt");

    // `swamp_51` / `knaar_60` style (`UByte_64 == 3`, `Boolean_29 = 1`, `Boolean_30 = 1`, `ref_axis` active):
    // requires an active boss nearby so non-boss `Cam_ForceRefAxis` triggers (like `flash_10`'s
    // curved-punch cart) stay in free orbit while real bossfights activate.
    let cv = &mut w.actors[1].mind.as_mut().unwrap().vars;
    cv[64] = Value::Int(3);
    cv[29] = Value::Int(1);
    cv[30] = Value::Int(1);
    w.camera.forced_position_active = false;
    w.camera.forced_target_active = false;
    w.camera.forced_ref_axis_active = true;
    assert!(!w.is_boss_camera_active(), "non-forced Boolean_29/30 + ref_axis without a boss must stay free orbit");
    let mut boss = w.actors[0].clone();
    boss.name = "RazoffFinal".to_owned();
    boss.model = Some("NIN_m_RazoffFinal".to_owned());
    boss.data = ptr(0x250);
    w.actors.push(boss);
    w.by_data.insert(ptr(0x250), 2);
    assert!(w.is_boss_camera_active(), "Boolean_29/30 + ref_axis boss camera must activate when boss is active");
    assert!(w.is_camera_scripted());
    assert!(!w.is_cutscene_skippable());

    // Clear overrides -> returns to normal free orbit camera.
    let cv = &mut w.actors[1].mind.as_mut().unwrap().vars;
    cv[29] = Value::Int(0);
    cv[30] = Value::Int(0);
    w.camera.forced_ref_axis_active = false;
    assert!(!w.is_boss_camera_active());
    assert!(!w.is_camera_scripted());
}

#[test]
fn non_rocket_fist_never_hijacks_camera_and_brain_freq_throttles() {
    let body = vec![
        proc("SetBrainComputeFrequency", vec![int(4)]),
        op("Operator_PlusAffect", vec![var(0), int(1)]),
    ];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Int]);
    ticks(&mut w, 12);
    // Turn 1 runs immediately; then once every 4 ticks -> 3 thoughts in 12 ticks.
    let thoughts = w.actors[0].mind.as_ref().unwrap().vars[0].int();
    assert!((3..=4).contains(&thoughts), "SetBrainComputeFrequency(4) should throttle 12 ticks to ~3 thoughts (got {thoughts})");

    // Non-rocket `YAM_Poing` (Boolean_3 == false) as leftover camera target must NOT
    // count as scripted camera, and killing the fist clears `target_actor`.
    w.actors[0].name = "Rayman".to_owned();
    w.main_actor = Some(0);
    let mut fist = w.actors[0].clone();
    fist.name = "Alw_Poing_I1".to_owned();
    fist.model = Some("YAM_Poing".to_owned());
    fist.data = ptr(0x300);
    fist.mind.as_mut().unwrap().vars = vec![Value::Int(0); 8];
    w.actors.push(fist);
    w.by_data.insert(ptr(0x300), 1);
    w.camera.updated = true;
    w.camera.layers[1].target_actor = Some(1);
    assert!(!w.is_camera_scripted(), "normal non-rocket YAM_Poing fist must not hijack camera");
    // When Shock Rocket is active (`Boolean_3 == true`), camera DOES follow the rocket!
    w.actors[1].mind.as_mut().unwrap().vars[3] = Value::Int(1);
    assert!(w.is_camera_scripted(), "active Shock Rocket fist (Boolean_3=1) must drive camera");
    // Killing the rocket fist clears the camera target and releases camera control.
    w.actors[1].active = false;
    w.clear_camera_target_if(1);
    assert_eq!(w.camera.layers[1].target_actor, None, "killing fist must clear camera target");
    assert!(!w.is_camera_scripted());
}

#[test]
fn shoe_kart_crash_flip_hops_upward_not_underground() {
    let base = Mat4::from_translation(Vec3::new(10.0, 20.0, 0.0));
    let ov = crate::world::ChannelOverride {
        extra_rotation: glam::Mat3::from_rotation_x(std::f32::consts::PI), // 180 deg upside-down flip
        local_offset: Vec3::new(0.0, 0.0, 0.7),                              // +0.7 * Sinus(90 deg) crash hop
        ..Default::default()
    };
    let out = ov.apply(base);
    assert!(
        out.w_axis.z > 0.65,
        "RelativeMoveModule +Z hop must lift Shoe Kart upward even when upside-down (got z={})",
        out.w_axis.z
    );
}

#[test]
fn carrying_object_enables_targeting_reticle_without_strafe_lock() {
    let body = vec![
        proc("LaunchAGO", vec![int(10005), vec3(4.0, 5.0, 2.0), vec3(0.0, 0.0, 0.0), int(0), real(2.0)]),
        proc("LaunchAGO", vec![int(10033), vec3(4.0, 5.0, 2.0), vec3(0.0, 0.0, 0.0), int(0), real(2.5)]),
    ];
    let vars = vec![DsgType::Perso; 170];
    let m = model(vec![behavior(1, vec![body])], vec![], &vars);
    let mut w = world(m, 1, 2, &vars, HashMap::new());
    w.main_actor = Some(0);
    let plum_ptr = w.actors[1].data;

    // Neither strafe-locked (`Perso_147`) nor carrying (`Perso_167`): suppressed.
    ticks(&mut w, 1);
    assert!(w.effects.particles.is_empty(), "passive reticle must stay suppressed when not locking or carrying");

    // Carrying a plum (`Perso_167` valid): targeting reticle (`10005` + `10033`) appears!
    w.actors[0].mind.as_mut().unwrap().vars[167] = Value::Ptr(Some(plum_ptr));
    assert!(w.is_carrying_object());
    ticks(&mut w, 1);
    assert!(w.effects.particles.iter().any(|p| p.kind == 10005), "outer targeting ring must show while carrying plum");
    assert!(w.effects.particles.iter().any(|p| p.kind == 10033), "inner targeting crosshair must show while carrying plum");
}

#[test]
fn custom_bit_18_destroys_actor_on_anim_end_and_spawns_swamp_83_grapple_hook() {
    // 1. Unit check: setting bit 18 (`0x20000`, e.g. `ChangeManyCustomBits(229376, 229376)`)
    // destroys the actor as soon as its one-shot death animation reaches its final frame.
    let die_state = ptr(0x710);
    let states: HashMap<_, _> = [(
        die_state,
        StateInfo { frames: 4.0, speed: 60.0, next: None, custom_bits: 0, mechanics: None, animation: None },
    )]
    .into();
    let body = vec![proc("ChangeManyCustomBits", vec![int(229_376), int(229_376)])];
    let mut w = world(model(vec![behavior(1, vec![body])], vec![], &[]), 1, 1, &[], states);
    w.actors[0].state = Some(die_state);
    ticks(&mut w, 3);
    assert!(w.actors[0].active, "actor stays active while death animation is still playing");
    ticks(&mut w, 2);
    assert!(!w.actors[0].active, "custom bit 18 (0x20000) must kill actor once death animation ends");

    // 2. Real-level check in `swamp_83`: when `FRG_Caggarde_A` enters its death macro
    // (`caggarde.state12` + `229376`), it dies cleanly, triggering `FRG_Bonus_Grappin_C`
    // to spawn and reveal `FRG_LumGrappin_C` (the missing LockJaw flying hook).
    let Some(dir) = std::env::var_os("R3_DATA")
        .map(std::path::PathBuf::from)
        .or_else(r3_data::install::guess)
        .and_then(|d| r3_data::install::data_dir(&d))
    else {
        return;
    };
    let level = r3_data::level::Level::load(&dir, "swamp_83").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut sw = World::new(&level, ai, &chars);
    // Let the arrival cutscene finish so `ODA_GenArrival` does not snap Rayman back to spawn.
    ticks(&mut sw, 200);
    let cagg = sw.find("FRG_Caggarde_A").unwrap();
    let lum = sw.find("FRG_LumGrappin_C").unwrap();
    assert!(!sw.actors[lum].visible(), "FRG_LumGrappin_C starts hidden before FRG_Caggarde_A dies");
    // Place Rayman in the room next to `FRG_Caggarde_A` and enter `macro@lvl:0x4c692c`'s death
    // state (`caggarde.state12` = `lvl:0x40d684`, 35 frames @ 30fps, next = None) + custom bits `229376`.
    let cagg_pos = sw.actors[cagg].position();
    if let Some(main) = sw.main_actor {
        sw.actors[main].set_position(cagg_pos + Vec3::new(3.0, 0.0, 0.0));
    }
    sw.actors[cagg].state = Some(Ptr::new(r3_data::level::memory::FileId::Lvl, 0x40d684));
    sw.actors[cagg].frame = 0.0;
    sw.actors[cagg].action_ended = false;
    sw.actors[cagg].custom_bits |= 229_376;
    // 70 ticks for `caggarde.state12` (35f @ 30fps) to finish and kill `FRG_Caggarde_A`,
    // plus ~42 ticks (700 ms) for `FRG_Bonus_Grappin_C`'s sparkle trail before revealing `FRG_LumGrappin_C`.
    ticks(&mut sw, 140);
    assert!(!sw.actors[cagg].active, "FRG_Caggarde_A must die via KILL_ON_ANIM_END after state12 finishes");
    assert!(sw.actors[lum].visible(), "FRG_LumGrappin_C LockJaw flying hook must appear after FRG_Caggarde_A dies");
}

#[test]
fn wood_50_squished_rayman_never_loses_controls_after_stomp() {
    let Some(dir) = std::env::var_os("R3_DATA")
        .map(std::path::PathBuf::from)
        .or_else(r3_data::install::guess)
        .and_then(|d| r3_data::install::data_dir(&d))
    else {
        return;
    };
    let level = r3_data::level::Level::load(&dir, "wood_50").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut w = World::new(&level, ai.clone(), &chars);
    for tick in 0..2400 {
        w.set_sound_playback_status(false, false);
        w.step(1.0 / 60.0);
        if tick > 30 && !w.cinemascope && w.cine.active_camera.is_none() {
            break;
        }
    }
    let ray = w.find("Rayman").unwrap();
    let mc = w.find("LAU_mMastercagSnipe_I1").unwrap();
    let ray_model = w.actors[ray].mind.as_ref().unwrap().model;
    let mc_model = w.actors[mc].mind.as_ref().unwrap().model;
    let rule12 = ai.model(ray_model).unwrap().rules[12].at;
    let reflex9 = ai.model(ray_model).unwrap().reflexes[9].at;
    let mc_rule17 = ai.model(mc_model).unwrap().rules[17].at;
    let mc_rule7 = ai.model(mc_model).unwrap().rules[7].at;

    // Put Rayman into squished `rule[12]` with `state174` (walk) and `NO_AI`
    // while Master Kaag is in `rule[17]` (`Boolean_49 = true`), reproducing
    // Master Kaag's stomp finisher.
    w.actors[ray].set_position(Vec3::new(12.0, -1.8, -3.0));
    w.actors[ray].prev_transform = w.actors[ray].transform;
    if let Some(st174) = chars
        .characters
        .iter()
        .find(|c| c.node == w.actors[ray].node)
        .and_then(|c| c.states.values().find(|s| s.index == 174))
        .map(|s| s.at)
    {
        w.actors[ray].state = Some(st174);
    }
    if let Some(m) = w.actors[ray].mind.as_mut() {
        m.rule = Some(rule12);
        m.reflex = Some(reflex9);
        if let Some(v) = m.vars.get_mut(174) {
            *v = Value::Int(w.clock.time_ms as i32);
        }
        if let Some(v) = m.vars.get_mut(186) {
            *v = Value::Int(0);
        }
    }
    w.actors[ray].custom_bits |= crate::world::custom_bits::NO_AI;
    if let Some(m) = w.actors[mc].mind.as_mut() {
        m.rule = Some(mc_rule17);
        if let Some(v) = m.vars.get_mut(49) {
            *v = Value::Bool(true);
        }
    }

    // While `NO_AI` holds Rayman during `rule[17]`, he must NOT drift blindly
    // away in `state174`, AND Jump presses must still count toward `Int_186`.
    let start_pos = w.actors[ray].position();
    let jump_key = w.controls.key_for("Action_Sauter").expect("Action_Sauter key");
    for i in 0..10 {
        w.input.keys.clear();
        if i % 2 == 0 {
            w.input.keys.insert(jump_key);
        }
        w.step(1.0 / 60.0);
    }
    let drift = (w.actors[ray].position() - start_pos).truncate().length();
    assert!(drift < 0.25, "squished Rayman under NO_AI must not drift blindly (drift={drift:.2}u)");
    let taps = w.actors[ray].mind.as_ref().unwrap().vars.get(186).map_or(0, Value::int);
    assert!(taps >= 4, "Jump taps during NO_AI squish must count toward Int_186 (got {taps})");

    // When Master Kaag exits `rule[17]` via `rule[7]` (the blue-switch branch
    // that forgets to clear `Boolean_49` and `MainActor` bit 17!), Rayman's
    // `NO_AI` and `Boolean_49` must clear immediately so he recovers right away.
    w.input.keys.clear();
    if let Some(m) = w.actors[mc].mind.as_mut() {
        m.rule = Some(mc_rule7);
    }
    w.step(1.0 / 60.0);
    assert_eq!(
        w.actors[ray].custom_bits & crate::world::custom_bits::NO_AI,
        0,
        "Rayman NO_AI must clear immediately once Master Kaag leaves stomp rule[10/17/22]"
    );
    assert!(
        !w.actors[mc].mind.as_ref().unwrap().vars.get(49).is_some_and(Value::truthy),
        "Master Kaag Boolean_49 must clear when leaving stomp rule[10/17/22]"
    );
    // Tap Jump once more: with `Int_186 >= 4` already accumulated, Rayman pops right back to `rule[1]`.
    w.input.keys.insert(jump_key);
    w.step(1.0 / 60.0);
    w.input.keys.clear();
    w.step(1.0 / 60.0);
    let final_rule = w.actors[ray]
        .mind
        .as_ref()
        .and_then(|m| m.rule)
        .and_then(|r| ai.behavior_ref(r))
        .map(|b| b.index);
    assert_eq!(final_rule, Some(1), "Rayman must promptly recover from squish rule[12] to rule[1]");
}

#[test]
fn wood_50_announcer_dialogue_routes_to_voice_and_prevents_overlap() {
    let Some(dir) = std::env::var_os("R3_DATA")
        .map(std::path::PathBuf::from)
        .or_else(r3_data::install::guess)
        .and_then(|d| r3_data::install::data_dir(&d))
    else {
        return;
    };
    let bank = r3_data::sound::SoundBank::load_for_level(&dir, "wood_50").unwrap();
    let dialogue = bank.dialogue_event_ids();
    // Wood_50 stage-2 Teensie sports announcer lines (`Play_VD_WO50_PtzS_*`) must be classified as dialogue.
    for ev in [0x0051_0007_u32, 0x0051_0009, 0x0051_000a, 0x0051_0011, 0x0051_005a] {
        assert!(dialogue.contains(&ev), "expected announcer line {ev:#x} in dialogue_event_ids");
    }
    // Short vocalization grunts (`Play_VOr_RmAttack01`) and SFX must stay on the Sound bus.
    assert!(!dialogue.contains(&0x000d_0006), "Play_VOr_RmAttack01 grunt must not be classified as Voice dialogue");
    assert!(!dialogue.contains(&0x002a_00cf), "Play_BDr_LogoOn01 switch SFX must not be classified as Voice dialogue");

    let level = r3_data::level::Level::load(&dir, "wood_50").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut w = World::new(&level, ai, &chars);
    w.set_sound_bank_info(
        bank.stop_event_ids(),
        bank.ambiance_event_ids(),
        bank.jingle_event_ids(),
        dialogue,
    );
    let _ = w.take_sound_commands();
    let stdcam = w.find("StdCamer").unwrap();
    assert!(!w.sound.is_voice_playing());
    // Firing `Play_VD_WO50_PtzS_02_01` via `SND_SendSoundRequest` (as `LAU_mGestionSnipers_Wood50` does)
    // must route onto `SoundCategory::Voice` and immediately set `SND_IsVoicePlaying() == true`.
    assert!(w.sound_procedure("SND_SendSoundRequest", &[Value::Int(0x0051_0007)], stdcam));
    assert!(w.sound.is_voice_playing(), "SND_IsVoicePlaying() must become true immediately for Play_VD_* announcer line");
    let cmds = w.take_sound_commands();
    assert!(
        cmds.iter().any(|c| matches!(c, crate::SoundCommand::Play { category: crate::SoundCategory::Voice, event_id: 0x0051_0007, .. })),
        "expected announcer line to emit on SoundCategory::Voice, got {cmds:?}"
    );
}

#[test]
fn wood_50_mastercag_turn_rate_and_foot_grounding() {
    let Some(dir) = std::env::var_os("R3_DATA")
        .map(std::path::PathBuf::from)
        .or_else(r3_data::install::guess)
        .and_then(|d| r3_data::install::data_dir(&d))
    else {
        return;
    };
    let level = r3_data::level::Level::load(&dir, "wood_50").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut w = World::new(&level, ai.clone(), &chars);
    for tick in 0..2400 {
        w.set_sound_playback_status(false, false);
        w.step(1.0 / 60.0);
        if tick > 30 && !w.cinemascope && w.cine.active_camera.is_none() {
            break;
        }
    }
    let mc = w.find("LAU_mMastercagSnipe_I1").unwrap();
    let mc_model = w.actors[mc].mind.as_ref().unwrap().model;
    let rule23 = ai.model(mc_model).unwrap().rules[23].at;
    let st26 = chars
        .characters
        .iter()
        .find(|c| c.node == w.actors[mc].node)
        .and_then(|c| c.states.values().find(|s| s.index == 26))
        .unwrap()
        .at;

    // Activate Phase 2 wave manager (`Perso_8` custom bit 17 = 0, just as `rule[25]` does)
    // so `macro@lvl:0x151e04()` does not immediately end Phase 2 on tick 1.
    if let Some(gs) = w.find("LAU_mGestionSnipers_GestionCRS") {
        w.actors[gs].custom_bits &= !crate::world::custom_bits::NO_AI;
    }
    // Place Master Kaag on the arena floor in player-controlled walk (`rule[23]`, `state26`, `mech = 0x2825` GRAVITY).
    w.actors[mc].set_position(Vec3::new(15.0, 8.0, -3.10));
    w.actors[mc].prev_transform = w.actors[mc].transform;
    w.actors[mc].state = Some(st26);
    w.actors[mc].frame = 0.0;
    if let Some(m) = w.actors[mc].mind.as_mut() {
        m.rule = Some(rule23);
    }

    // Hold full right stick (90 deg right of current facing) for 0.5s (30 ticks):
    // turning should be smooth & controllable (~35-75 deg in 0.5s, never >110 deg twitchy spin),
    // and neither foot sole may sink below the arena floor during the lifted-foot walk cycle.
    let init_fwd = w.actors[mc].sighting().truncate().normalize_or(Vec3::Y.truncate());
    let right_dir = Vec3::new(init_fwd.y, -init_fwd.x, 0.0);
    w.input.stick = [1.0, 0.0];
    w.input.world_stick = right_dir;

    let mut worst_clip = 0.0f32;
    let mut max_root_z = f32::NEG_INFINITY;
    for tick in 0..120 {
        w.step(1.0 / 60.0);
        let root_z = w.actors[mc].position().z;
        max_root_z = max_root_z.max(root_z);
        for ch in [5_i16, 6_i16] {
            if let Some(m) = w.channel_transform(mc, ch) {
                let foot = m.w_axis.truncate();
                let sole_z = foot.z - 2.05;
                if let Some(hit) = w.collision.ray_static_where(
                    Vec3::new(foot.x, foot.y, -1.4),
                    Vec3::new(foot.x, foot.y, -5.2),
                    true,
                    |f| f & (r3_data::level::collision::flags::NO_COLLISION | r3_data::level::collision::flags::WATER) == 0,
                ) {
                    if hit.normal.z > 0.70 {
                        worst_clip = worst_clip.max(hit.point.z - sole_z);
                    }
                }
            }
        }
        if tick == 29 {
            let end_fwd = w.actors[mc].sighting().truncate().normalize_or(Vec3::Y.truncate());
            let turned_deg = init_fwd.dot(end_fwd).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                (25.0..=85.0).contains(&turned_deg),
                "Master Kaag 0.5s full-stick turn should be controllable (~35-70 deg), got {turned_deg:.1} deg"
            );
        }
    }
    assert!(
        worst_clip < 0.06,
        "Master Kaag feet must not clip through the arena floor during state26 walk (worst_clip={worst_clip:.3}u)"
    );
    assert!(
        max_root_z < -2.0,
        "Master Kaag must stay grounded on the arena floor and never self-lift into the sky (max_root_z={max_root_z:.2})"
    );

    // Also verify Phase-1 boss rules (`rule[6]` with `Perso_4`/`Perso_5` foot actors active)
    // stay solidly grounded on the arena floor for 2 full seconds without flying up!
    let rule6 = ai.model(mc_model).unwrap().rules[6].at;
    w.actors[mc].set_position(Vec3::new(9.5, -0.8, -3.22));
    w.actors[mc].prev_transform = w.actors[mc].transform;
    if let Some(m) = w.actors[mc].mind.as_mut() {
        m.rule = Some(rule6);
        if let Some(v) = m.vars.get_mut(134) {
            *v = Value::Float(-3.22);
        }
    }
    let mut phase1_max_z = f32::NEG_INFINITY;
    for _ in 0..120 {
        w.step(1.0 / 60.0);
        phase1_max_z = phase1_max_z.max(w.actors[mc].position().z);
    }
    assert!(
        phase1_max_z < -1.8,
        "Master Kaag Phase-1 boss must never self-lift off its own foot colliders (phase1_max_z={phase1_max_z:.2})"
    );
}

#[test]
fn wood50_phase2_mastercag_never_glides_or_escapes_arena() {
    let Ok(dir) = std::env::var("R3_DATA") else { return };
    let level = r3_data::level::Level::load(std::path::Path::new(&dir), "wood_50").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut w = World::new(&level, ai.clone(), &chars);

    // Advance past intro cutscene so the arena is live.
    for tick in 0..2400 {
        w.set_sound_playback_status(false, false);
        w.step(1.0 / 60.0);
        if tick > 30 && !w.cinemascope && w.cine.active_camera.is_none() {
            break;
        }
    }
    let mc = w.find("LAU_mMastercagSnipe_I1").unwrap();
    let mc_model = w.actors[mc].mind.as_ref().unwrap().model;
    // Mirror `Mastercag.rule[12]` Phase-2 entry: activate ZDM 1 & 2 and wake
    // `Perso_4`/`Perso_5` foot stompers so `Move::run` executes full collision +
    // `STEP_DOWN` with `Mastercag`'s own `ZDR` active!
    if let Some(zones) = w.actors[mc].zones.as_mut() {
        zones.force(r3_data::level::collision::ZoneKind::Zdm, 0, 1);
        zones.force(r3_data::level::collision::ZoneKind::Zdm, 1, 1);
    }
    let mc_vars = w.actors[mc].mind.as_ref().unwrap().vars.clone();
    for vi in [4usize, 5] {
        if let Some(p) = mc_vars.get(vi).and_then(Value::ptr) {
            if let Some(&id) = w.by_data.get(&p) {
                w.actors[id].custom_bits &= !crate::world::custom_bits::NO_AI;
            }
        }
    }
    let rule27 = ai.model(mc_model).unwrap().rules[27].at;
    let st11 = chars
        .characters
        .iter()
        .find(|c| c.node == w.actors[mc].node)
        .unwrap()
        .states
        .values()
        .find(|s| s.index == 11)
        .unwrap()
        .at;
    w.actors[mc].set_position(Vec3::new(9.5, -0.8, -3.12));
    w.actors[mc].prev_transform = w.actors[mc].transform;
    w.actors[mc].state = Some(st11);
    if let Some(m) = w.actors[mc].mind.as_mut() {
        m.rule = Some(rule27);
        if let Some(v) = m.vars.get_mut(134) {
            *v = Value::Float(-3.22);
        }
    }
    let jump_key = w.controls.key_for("Action_Sauter").unwrap();
    let mut walk_max_z = f32::NEG_INFINITY;
    let mut walk_min_z = f32::INFINITY;
    let mut max_xy = 0.0f32;
    for tick in 0..500 {
        w.input.keys.clear();
        if tick == 150 {
            w.input.keys.insert(jump_key);
        }
        // Walk across the arena, jump at t=150, then push straight toward `LAU_mGenColMastercag_I1`
        // at `(26.6, 35.2)` to exercise `RelativeMovePerso(..., 1)` arena boundary pushback.
        let dir_xy = if tick < 300 {
            let ang = (tick as f32) * 0.015;
            Vec3::new(ang.cos(), ang.sin(), 0.0)
        } else {
            Vec3::new(0.45, 0.89, 0.0)
        };
        w.input.stick = [0.0, 1.0];
        w.input.world_stick = dir_xy;
        w.step(1.0 / 60.0);
        let p = w.actors[mc].position();
        let rule = w.actors[mc]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| ai.behavior_ref(r))
            .map(|b| b.index);
        if rule != Some(24) {
            walk_max_z = walk_max_z.max(p.z);
            walk_min_z = walk_min_z.min(p.z);
        }
        max_xy = max_xy.max((p.x - 9.5).hypot(p.y + 0.8));
    }
    assert!(
        walk_max_z < -1.8,
        "Phase-2 player-controlled Master Kaag must never glide into the air on its own ZDR (walk_max_z={walk_max_z:.2})"
    );
    assert!(
        walk_min_z > -4.0,
        "Phase-2 player-controlled Master Kaag must not sink through the arena floor (walk_min_z={walk_min_z:.2})"
    );
    assert!(
        max_xy < 80.0,
        "RelativeMovePerso(..., 1) arena boundary pushback must keep Master Kaag inside the arena (max_xy={max_xy:.1})"
    );
}

#[test]
fn intro15_wooden_plank_bridges_keep_rayman_grounded_and_upright() {
    let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from) else { return };
    let level = r3_data::level::Level::load(&dir, "intro_15").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut w = World::new(&level, ai.clone(), &chars);
    let ray = w.main_actor.unwrap();
    for tick in 0..7200 {
        w.set_sound_playback_status(false, false);
        w.step(1.0 / 60.0);
        let st_idx = w.actors[ray]
            .state
            .and_then(|sp| chars.characters.iter().find(|ch| ch.node == w.actors[ray].node)?.states.get(&sp).map(|s| s.index));
        if tick > 60 && !w.cinemascope && st_idx == Some(0) {
            break;
        }
    }

    // Both rocking SPO plank bridges (`FRG_SpoPont_A` & `FRG_SpoPont_E`) must
    // carry Rayman upright without pitching his transform or dropping into air.
    let base_a0 = Vec3::new(64.6, 52.0, 2.50);
    let base_a1 = Vec3::new(60.5, 36.5, 2.50);
    let dir_a = (base_a1 - base_a0).truncate().normalize().extend(0.0);
    let perp_a = Vec3::new(-dir_a.y, dir_a.x, 0.0);

    let base_e0 = Vec3::new(239.2, 16.5, -3.50);
    let base_e1 = Vec3::new(252.5, 25.5, -2.20);

    let cases: [(&str, Vec3, Vec3, f32); 6] = [
        ("A_S_center", base_a0, base_a1, 1.0),
        ("A_N_center", base_a1, base_a0, 1.0),
        ("A_S_left", base_a0 + perp_a * 0.9, base_a1 + perp_a * 0.9, 1.0),
        ("A_S_slow", base_a0, base_a1, 0.45),
        ("E_NE_center", base_e0, base_e1, 1.0),
        ("E_SW_center", base_e1, base_e0, 1.0),
    ];
    for (label, p0, p1, stick_mag) in cases {
        let dir = (p1 - p0).truncate().normalize().extend(0.0);
        let z0 = w
            .collision
            .ray(Vec3::new(p0.x, p0.y, p0.z + 3.0), Vec3::new(p0.x, p0.y, p0.z - 4.0), true)
            .map_or(p0.z, |h| h.point.z + 0.05);
        w.actors[ray].transform = glam::Mat4::from_translation(Vec3::new(p0.x, p0.y, z0));
        w.actors[ray].prev_transform = w.actors[ray].transform;
        w.actors[ray].speed = Vec3::ZERO;
        w.actors[ray].motion.platform = None;
        w.input.stick = [0.0, 0.0];
        w.input.world_stick = Vec3::ZERO;
        for _ in 0..25 {
            w.step(1.0 / 60.0);
        }
        assert!(w.actors[ray].motion.on_ground, "{label}: Rayman should be settled on ground before walking");
        let mut air_ticks = 0usize;
        let mut min_up_z = 1.0f32;
        let mut reached = false;
        for _ in 0..480 {
            w.input.stick = [0.0, stick_mag];
            w.input.world_stick = dir * stick_mag;
            w.step(1.0 / 60.0);
            let a = &w.actors[ray];
            min_up_z = min_up_z.min(a.transform.z_axis.z);
            if !a.motion.on_ground {
                air_ticks += 1;
            }
            if (a.position() - p1).truncate().dot(dir.truncate()) >= -0.5 {
                reached = true;
                break;
            }
        }
        assert!(reached, "{label}: Rayman did not finish crossing the intro_15 plank bridge");
        assert_eq!(air_ticks, 0, "{label}: Rayman briefly dropped into air ({air_ticks} ticks) on intro_15 plank bridge");
        assert!(min_up_z > 0.999, "{label}: rocking plank tilted Rayman's upright transform (min_up_z={min_up_z:.4})");
    }
}

#[test]
fn campaign_manifest_and_progression_flow_cover_full_game() {
    use crate::campaign;
    use crate::SaveState;

    // 1. Canonical progression logic works standalone (without R3_DATA).
    assert_eq!(campaign::CAMPAIGN_WORLDS.len(), 9);
    assert!(!campaign::is_return_to_menu_map("menu_00"));
    assert!(!campaign::is_return_to_menu_map("menu_10"));
    assert!(!campaign::is_return_to_menu_map("menu_20"));
    assert!(!campaign::is_return_to_menu_map("menu_30"));
    assert!(campaign::is_return_to_menu_map("menumap"));
    assert!(campaign::is_return_to_menu_map("menu_40"));

    let mut save = SaveState::new_campaign();
    assert_eq!(save.continue_level(), "intro_10");
    assert!(save.is_world_unlocked(1));
    assert!(!save.is_world_unlocked(2));

    // Walk through World 1 -> World 2 -> revisit World 1 -> finish campaign at lept_15 -> staff -> endgame.
    for (cur, next) in [
        ("intro_10", "intro_15"),
        ("intro_15", "intro_17"),
        ("intro_17", "intro_20"),
        ("intro_20", "menu_00"),
        ("menu_00", "sk8_00"),
        ("sk8_00", "wood_11"),
    ] {
        save.record_stage_completed(cur, Some(next), false);
    }
    assert_eq!(save.continue_level(), "wood_11");
    assert_eq!(save.furthest_env(), 2);
    assert!(save.is_world_unlocked(2));
    assert!(!save.is_world_unlocked(3));

    // Replaying World 1 must keep wood_11 as continue_level & furthest_level.
    save.record_stage_entered("intro_10", true);
    save.record_stage_completed("intro_10", Some("intro_15"), true);
    assert_eq!(save.continue_level(), "wood_11");
    assert_eq!(save.furthest_level.as_deref(), Some("wood_11"));

    // Completing lept_15 -> staff sets end_of_game and unlocks all 9 worlds.
    save.record_stage_completed("lept_15", Some("staff"), false);
    assert!(save.end_of_game);
    assert!((save.completion_fraction() - 1.0).abs() < 1e-6);
    for env in 1..=9 {
        assert!(save.is_world_unlocked(env), "World {env} should be unlocked after finishing campaign");
    }

    // 2. When R3_DATA is present, verify every single stage in the 9-world chain exists in Gamedatabin.
    if let Some(dir) = std::env::var_os("R3_DATA").map(std::path::PathBuf::from) {
        let lvl = r3_data::level::Level::load(&dir, "intro_10").unwrap();
        for st in campaign::all_stages() {
            assert!(
                lvl.fix.levels.iter().any(|l| l.eq_ignore_ascii_case(st.id)),
                "Campaign stage `{}` missing from Gamedatabin Fix.lvl",
                st.id
            );
        }
    }
}

#[test]
fn intro_15_final_cutscene_hoodlums_jump_through_door_hole() {
    let Some(dir) = std::env::var_os("R3_DATA")
        .map(std::path::PathBuf::from)
        .or_else(r3_data::install::guess)
        .and_then(|d| r3_data::install::data_dir(&d))
    else {
        return;
    };
    let level = r3_data::level::Level::load(&dir, "intro_15").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut world = World::new(&level, ai, &chars);
    for _ in 0..10 {
        world.step(1.0 / 30.0);
    }
    world.end_cine("");
    // Stand Rayman near the Fairy Council courtyard (off to the side of the door)
    // and clear NO_AI on the courtyard actors (as happens after freeing Globox
    // and hitting `FRG_SwitchSwap_01` before `cine_intro15_03c`). Without
    // `disable_ai` (+0x11C) in `bind_cine_track`, `FRG_BaffeSimple_01`/`02`
    // would run `ODA_mBaffeSimple.rule[1]` (`ChangeSightingAccordingTime`) and
    // rotate their cutscene `ref_transform` sideways straight through the wall!
    let ray = world.find("Rayman").unwrap();
    world.actors[ray].set_position(Vec3::new(370.0, 72.0, 8.0));
    let b1 = world.find("FRG_BaffeSimple_01").unwrap();
    let b2 = world.find("FRG_BaffeSimple_02").unwrap();
    let glob = world.find("NIN_m_Glob_IN15_I1").unwrap();
    let swap = world.find("NIN_m_SwapSpoDoor_I1").unwrap();
    for aid in [b1, b2, glob, swap] {
        world.actors[aid].custom_bits &= !crate::world::custom_bits::NO_AI;
    }
    world.step(1.0 / 30.0);
    world.start_cine("cine_intro15_03c");

    let intact_door = world.spo_by_at[&r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Lvl, 0x1de360)];
    let smashed_door = world.spo_by_at[&r3_data::level::memory::Ptr::new(r3_data::level::memory::FileId::Lvl, 0x1d6674)];

    let mut b1_passed_hole = false;
    let mut b2_passed_hole = false;
    let mut door_swapped = false;
    for _ in 0..250 {
        world.step(1.0 / 30.0);
        if !world.cine.is_playing("cine_intro15_03c") {
            break;
        }
        // `disable_ai` (+0x11C) must keep `NO_AI` set on both Slapdashes so their
        // `ref_transform` stays aligned to the world +X/+Y reference frame.
        for &(label, aid) in &[("b1", b1), ("b2", b2)] {
            let a = &world.actors[aid];
            assert!(
                a.custom_bits & crate::world::custom_bits::NO_AI != 0,
                "{label} must have NO_AI set during cine_intro15_03c"
            );
            assert!(
                a.transform.x_axis.truncate().dot(Vec3::X) > 0.99,
                "{label} cutscene ref_transform rotated away from door: x={:?}",
                a.transform.x_axis.truncate()
            );
            if let Some(ov) = a.cine_anim {
                if let Ok(pose) = world.banks[ov.bank].pose(ov.a3d as usize, ov.frame) {
                    if let Some(ch0) = pose.channels.first() {
                        let wp = (a.transform * Mat4::from_cols_array_2d(&ch0.world)).w_axis.truncate();
                        if (wp.x - 388.4).abs() < 2.2 && (wp.y - 88.0).abs() < 1.6 && wp.z > 9.0 && wp.z < 13.5 {
                            if aid == b1 {
                                b1_passed_hole = true;
                            } else {
                                b2_passed_hole = true;
                            }
                        }
                    }
                }
            }
        }
        // Globox has `disable_ai == 0` so `NIN_m_Glob_IN15.rule[1]` fires on
        // `UserEvent_IsSet(0)` at frame 40 and swaps the smashed door in!
        if (world.spos[intact_door].flags & 2) != 0 && (world.spos[smashed_door].flags & 2) == 0 {
            door_swapped = true;
        }
    }
    assert!(door_swapped, "Globox smashing the Fairy Council door must swap in the hole door during cine_intro15_03c");
    assert!(b1_passed_hole, "FRG_BaffeSimple_01 must jump straight through the door hole");
    assert!(b2_passed_hole, "FRG_BaffeSimple_02 must jump straight through the door hole");
}

#[test]
fn wood_10_walk_sneak_and_grimace_bindings_trigger_authentic_states() {
    let Some(dir) = std::env::var_os("R3_DATA")
        .map(std::path::PathBuf::from)
        .or_else(r3_data::install::guess)
        .and_then(|d| r3_data::install::data_dir(&d))
    else {
        return;
    };
    let level = r3_data::level::Level::load(&dir, "wood_10").unwrap();
    let chars = r3_data::level::character::Characters::read(&level).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&level).unwrap());
    let mut world = World::new(&level, ai, &chars);
    // Let the arrival flight finish (~7 s) so Rayman is idle and under player control.
    for _ in 0..240 {
        world.step(1.0 / 30.0);
    }
    let ray = world.find("Rayman").unwrap();
    let ray_place = |w: &World| w.actors[ray].state.and_then(|s| w.state_places.get(&s)).map(|&(p, _)| p);
    let ray_mode = |w: &World| w.actors[ray].mind.as_ref().map(|m| m.vars[0].int()).unwrap_or(-1);

    // 1. Holding Walk/Sneak (`stick = [0.0, 0.35]` → force 35 in 10..40) enters quiet
    //    walk-start `state83` and loops in authentic tiptoe sneak `state53` (`UByte_0 == 1`).
    let forward = world.actors[ray].sighting();
    world.input.stick = [0.0, 0.35];
    world.input.world_stick = forward * 0.35;
    let mut saw_sneak_loop = false;
    let mut saw_run_during_sneak = false;
    for _ in 0..30 {
        world.step(1.0 / 30.0);
        if ray_place(&world) == Some(53) && ray_mode(&world) == 1 {
            saw_sneak_loop = true;
        }
        if matches!(ray_place(&world), Some(2 | 54 | 84)) || ray_mode(&world) == 2 {
            saw_run_during_sneak = true;
        }
    }
    assert!(saw_sneak_loop, "holding Walk/Sneak stick (0.35) must enter tiptoe sneak state53 (UByte_0=1); got state={:?} mode={}", ray_place(&world), ray_mode(&world));
    assert!(!saw_run_during_sneak, "Walk/Sneak must never enter loud run states");

    // 2. Releasing Walk/Sneak (`stick = [0.0, 1.0]` → force 100 > 95) transitions into run (`state2`, `UByte_0 == 2`).
    world.input.stick = [0.0, 1.0];
    world.input.world_stick = forward;
    let mut saw_run = false;
    for _ in 0..15 {
        world.step(1.0 / 30.0);
        if matches!(ray_place(&world), Some(2 | 84)) && ray_mode(&world) == 2 {
            saw_run = true;
        }
    }
    assert!(saw_run, "full stick (1.0) must transition into run state2/state84 (UByte_0=2); got state={:?} mode={}", ray_place(&world), ray_mode(&world));

    // 3. Pressing Grimace (`Key_Affiche_Jauge` → `Action_Affiche_Jauge`) with grimace unlocked
    //    (`global.Boolean_6 = true`) transitions Rayman into `state173` (Grimace, `rule[50]`).
    world.input.stick = [0.0, 0.0];
    world.input.world_stick = Vec3::ZERO;
    for _ in 0..20 {
        world.step(1.0 / 30.0);
    }
    let global = world.find("global").unwrap();
    world.actors[global].mind.as_mut().unwrap().vars[6] = crate::value::Value::Bool(true);
    let grimace_key = world.controls.key_for("Key_Affiche_Jauge").expect("fix.lvl binds Key_Affiche_Jauge");
    world.input.keys.insert(grimace_key);
    let mut saw_grimace = false;
    for _ in 0..10 {
        world.step(1.0 / 30.0);
        if ray_place(&world) == Some(173) {
            saw_grimace = true;
        }
    }
    assert!(saw_grimace, "pressing Key_Affiche_Jauge with Grimace unlocked must enter rayman.state173");
}

#[test]
fn cheats_god_mode_and_one_hit_kill() {
    let vars = [DsgType::Int];
    let mut w = world(model(vec![behavior(1, vec![vec![]])], vec![], &vars), 1, 4, &vars, HashMap::new());
    w.actors[0].name = "Rayman".to_owned();
    w.actors[1].name = "global".to_owned();
    w.actors[2].name = "Hoodlum".to_owned();
    w.actors[3].name = "StdCamer".to_owned();
    w.main_actor = Some(0);
    w.actors[1].hit_points = 40;
    w.actors[1].hit_points_max = 40;
    w.actors[1].hit_points_limit = 80;
    w.actors[2].hit_points = 60;
    w.actors[2].hit_points_max = 60;

    // God Mode blocks player/global HP loss and kind-0 damage colliders,
    // while preserving benign colliders (e.g. kind 14 level walk-in).
    w.cheats.god_mode = true;
    w.hit_points_procedure("SubHitPoints", &[Value::Ptr(Some(w.actors[1].data)), Value::Int(15)], 2);
    assert_eq!(w.actors[1].hit_points, 40, "God Mode must block SubHitPoints on global");
    w.hit_points_procedure("SetHitPoints", &[Value::Ptr(Some(w.actors[1].data)), Value::Int(10)], 2);
    assert_eq!(w.actors[1].hit_points, 40, "God Mode must block SetHitPoints decrease on global");

    w.collider_procedure("SetColliderType", &[Value::Int(50), Value::Int(0)], 0, 2);
    w.collider_procedure("SetColliderReal", &[Value::Int(50), Value::Int(1), Value::Float(10.0)], 0, 2);
    assert_eq!(w.collider_condition("HitByCollider", 0), Some(false), "God Mode must ignore damage collider kind 0 on Rayman");

    w.collider_procedure("SetColliderType", &[Value::Int(50), Value::Int(14)], 0, 2);
    assert_eq!(w.collider_condition("HitByCollider", 0), Some(true), "God Mode must not block non-damage collider kind 14");

    // One-Hit Kill drops enemy HP to 0 on player attacks (including Rayman's melee kick
    // which sends attack type 0 in slot 0 and damage 4.0 in slot 1), while never altering
    // system actors like StdCamer or boosting enemy-vs-enemy hits (e.g. Swamp_81 intro).
    w.cheats.one_hit_kill = true;
    w.hit_points_procedure("SubHitPoints", &[Value::Ptr(Some(w.actors[2].data)), Value::Int(4)], 0);
    assert_eq!(w.actors[2].hit_points, 0, "One-Hit Kill must reduce enemy HP to 0 on player hit");

    // Rayman's melee kick (`YLT_RaymanModel.rule[35]`): kind 0, reals[0]=0 (type), reals[1]=4 (damage).
    w.collider_procedure("SetColliderType", &[Value::Int(255), Value::Int(0)], 2, 0);
    w.collider_procedure("SetColliderReal", &[Value::Int(255), Value::Int(0), Value::Float(0.0)], 2, 0);
    w.collider_procedure("SetColliderReal", &[Value::Int(255), Value::Int(1), Value::Float(4.0)], 2, 0);
    w.collider_procedure("SetColliderActor", &[Value::Int(255), Value::Int(0), Value::Ptr(Some(w.actors[0].data))], 2, 0);
    assert_eq!(w.actors[2].collider.unwrap().reals[0], 0.0, "One-Hit Kill must preserve attack type in slot 0");
    assert!(
        w.actors[2].collider.unwrap().reals[1] >= 255.0,
        "One-Hit Kill must boost melee kick damage (slot 1) on enemies"
    );

    // Enemy-vs-enemy hit (non-player caller 3 hitting enemy 2): must NOT be boosted by One-Hit Kill.
    w.actors[2].hit_points = 12;
    w.actors[2].collider = None;
    w.collider_procedure("SetColliderType", &[Value::Int(1000), Value::Int(0)], 2, 3);
    w.collider_procedure("SetColliderReal", &[Value::Int(1000), Value::Int(0), Value::Float(0.0)], 2, 3);
    w.collider_procedure("SetColliderReal", &[Value::Int(1000), Value::Int(1), Value::Float(10.0)], 2, 3);
    assert!(
        (w.actors[2].collider.unwrap().reals[1] - 10.0).abs() < 1e-4,
        "One-Hit Kill must not boost enemy-vs-enemy damage colliders"
    );
    w.hit_points_procedure("SubHitPoints", &[Value::Ptr(Some(w.actors[2].data)), Value::Int(10)], 2);
    assert_eq!(w.actors[2].hit_points, 2, "One-Hit Kill must not turn enemy-vs-enemy SubHitPoints into an instant kill");

    w.collider_procedure("SetColliderType", &[Value::Int(10), Value::Int(0)], 3, 0);
    w.collider_procedure("SetColliderReal", &[Value::Int(10), Value::Int(1), Value::Float(3.0)], 3, 0);
    assert!(
        (w.actors[3].collider.unwrap().reals[1] - 3.0).abs() < 1e-4,
        "One-Hit Kill must not alter system actor colliders"
    );
}

#[test]
fn channel_override_preserves_animated_scale() {
    // Regression test for RayKart (`Mic_mRayKart`): Rayman's channels are scaled
    // to 0.28125x in anim 90/91 while scripts rotate channels 0/1/2 every frame.
    let base = Mat4::from_scale_rotation_translation(
        Vec3::splat(0.28125),
        glam::Quat::from_rotation_z(0.5),
        Vec3::new(1.0, 2.0, 3.0),
    );
    let ov = crate::ChannelOverride {
        extra_rotation: glam::Mat3::from_rotation_z(0.35),
        ..Default::default()
    };
    let out = ov.apply(base);
    let sx = out.x_axis.truncate().length();
    let sy = out.y_axis.truncate().length();
    let sz = out.z_axis.truncate().length();
    assert!((sx - 0.28125).abs() < 1e-4 && (sy - 0.28125).abs() < 1e-4 && (sz - 0.28125).abs() < 1e-4,
        "RotateModule override must preserve base channel scale 0.28125, got ({sx}, {sy}, {sz})");
}

#[test]
fn cheats_infinite_suit_time_overwrite_and_clear_semantics() {
    let vars = [DsgType::Int; 65];
    let mut w = simple(vec![behavior(1, vec![vec![]])], &vars);
    w.actors[0].name = "global".to_owned();
    {
        let mv = &mut w.actors[0].mind.as_mut().unwrap().vars;
        mv[0] = Value::Int(5); // no suit initially
        mv[1] = Value::Int(0);
        mv[2] = Value::Int(-1);
        mv[6] = Value::Bool(false);
    }
    w.actors[0].hit_points = 30;
    w.actors[0].hit_points_max = 40;
    w.actors[0].hit_points_limit = 80;

    // Equip LockJaw (kind 2) with Infinite Suit Time enabled.
    w.cheats.infinite_suit_time = true;
    w.equip_suit(Some(2));
    assert_eq!(w.active_suit(), Some(2));
    for _ in 0..120 {
        w.step(1.0 / 60.0);
    }
    let start_ms = w.actors[0].mind.as_ref().unwrap().vars[1].int();
    assert_eq!(start_ms, w.clock.time_ms as i32, "Infinite Suit Time must refresh start timestamp while suit is active");
    assert_eq!(w.active_suit(), Some(2));

    // Collecting a new suit overwrites the active suit cleanly.
    w.equip_suit(Some(0));
    assert_eq!(w.active_suit(), Some(0));

    // Death (setting Int_0 = 5) clears the suit and Infinite Suit Time does not resurrect it.
    w.actors[0].mind.as_mut().unwrap().vars[0] = Value::Int(5);
    w.step(1.0 / 60.0);
    assert_eq!(w.active_suit(), None);

    // Instant actions: full/max HP and unlock Grimace.
    w.refill_and_max_health();
    assert_eq!((w.actors[0].hit_points, w.actors[0].hit_points_max), (80, 80));
    assert!(!w.is_grimace_unlocked());
    w.unlock_grimace();
    assert!(w.is_grimace_unlocked());
}

#[test]
fn cheats_super_jump_and_super_speed() {
    let vars = [DsgType::Int];
    let mut w = simple(vec![behavior(1, vec![vec![]])], &vars);
    w.actors[0].name = "Rayman".to_owned();
    w.main_actor = Some(0);
    w.actors[0].body = Some(crate::dynamics::Body {
        spheres: vec![crate::dynamics::BodySphere { centre: Vec3::new(0.0, 0.0, 0.8), radius: 0.8, flags: 0x4001 }],
    });

    w.cheats.super_jump = true;
    w.cheats.super_speed = true;
    w.physics_procedure("ImposeSpeedXYZ", &[Value::Float(4.0), Value::Float(10.0), Value::Float(12.0)], 0);
    let imp = w.actors[0].motion.imposed;
    // Super Speed must NOT mutate imposed velocity (which would compound 1.55^N per tick in helicopter hair).
    assert!((imp.axes[0].unwrap() - 4.0).abs() < 1e-3, "Super Speed must keep stored X velocity unmutated");
    assert!((imp.axes[1].unwrap() - 10.0).abs() < 1e-3, "Super Speed must keep stored Y velocity unmutated");
    assert!((imp.axes[2].unwrap() - 12.0 * 1.65).abs() < 1e-3, "Super Jump must scale upward Z jump impulse by 1.65");

    // Simulate 120 ticks of helicopter-hair feedback loop (`ImposeAbsoluteSpeed(GetSpeed)` every tick)
    // with Super Speed enabled: displacement is 1.55× faster, while stored speed NEVER compounds.
    w.actors[0].set_position(Vec3::ZERO);
    w.actors[0].speed = Vec3::new(6.0, 0.0, 0.0);
    let dt = 1.0 / 60.0;
    for _ in 0..120 {
        let cur = w.actors[0].speed;
        w.physics_procedure("ImposeAbsoluteSpeed", &[Value::Vector(Vec3::new(cur.x, cur.y, -1.5))], 0);
        w.step(dt);
    }
    let pos = w.actors[0].position();
    assert!(pos.is_finite() && w.actors[0].speed.is_finite(), "position and speed must remain finite");
    assert!(
        (w.actors[0].speed.x - 6.0).abs() < 1e-2,
        "Super Speed helicopter loop must not compound speed: got {:?}",
        w.actors[0].speed
    );
    assert!(
        (pos.x - 6.0 * 1.55 * 2.0).abs() < 0.15,
        "Super Speed must scale horizontal displacement by 1.55× without exploding: got x={}",
        pos.x
    );
}

#[test]
fn count_generated_objects_counts_live_children_per_generator() {
    // Actor 0 (`generator`) spawns copies of template actor 1 only while CountGeneratedObjects(Me) < 3.
    let template = pointer(NodeKind::PersoRef, ptr(0x1100));
    let guard = cond("Cond_Lesser", vec![func("CountGeneratedObjects", vec![keyword("Me", vec![])]), int(3)]);
    let spawn = set(var(0), func("GenerateObject", vec![template, vec3(1.0, 2.0, 3.0)]));
    let body = branch("If", guard, vec![spawn], None);
    let vars = [DsgType::Perso];
    let mut w = world(model(vec![behavior(1, vec![body]), behavior(2, vec![vec![]])], vec![], &vars), 1, 2, &vars, HashMap::new());
    w.actors[1].mind.as_mut().unwrap().rule = Some(ptr(2));
    w.actors[1].mind.as_mut().unwrap().start.0 = Some(ptr(2));
    w.actors[1].template = true;
    w.actors[1].active = false;
    w.always_slots = (0..8).map(|i| ptr(0x9000 + i * 0x80)).collect();

    ticks(&mut w, 20);
    let alive_children = w.actors.iter().filter(|a| a.active && a.generated_by == Some(0)).count();
    assert_eq!(alive_children, 3, "generator must stop at 3 children instead of flooding all 8 always_slots");
    // Killing one child lets the generator spawn exactly one replacement.
    let victim = w.actors.iter().position(|a| a.active && a.generated_by == Some(0)).unwrap();
    w.kill_actor(victim);
    ticks(&mut w, 5);
    let alive_after = w.actors.iter().filter(|a| a.active && a.generated_by == Some(0)).count();
    assert_eq!(alive_after, 3, "killing one generated child should allow exactly one respawn");
}

#[test]
fn change_sighting_according_time_turns_180_degrees_crisply() {
    // Regression test for Knaaren dead-end turnaround (`ChangeSightingAccordingTime(target, 0.01f)`):
    // when turning 180° from `-Y` to `+Y` with `tau = 0.01f`, shortest-arc angular rotation must
    // complete cleanly within a few 60Hz ticks instead of cancelling near zero and stalling.
    let turn = proc("ChangeSightingAccordingTime", vec![vec3(0.0, 1.0, 0.0), real(0.01)]);
    let mut w = world(model(vec![behavior(1, vec![vec![turn]])], vec![], &[]), 1, 1, &[], HashMap::new());
    // Default actor starts facing `-Y` (`sighting() = (0, -1, 0)`).
    assert!(w.actors[0].sighting().y < -0.99);
    for _ in 0..5 {
        w.step(1.0 / 60.0);
    }
    let s = w.actors[0].sighting();
    assert!(
        s.y > 0.99,
        "180° ChangeSightingAccordingTime(tau=0.01s) must complete within 5 ticks (got {s:?})"
    );
}

#[test]
fn angled_rope_climbing_maps_stick_along_slope_tangent() {
    // 1. Unit check: on a tilted CLIMBABLE_WALL (`n = [0.95, 0, 0.32]`, matching
    //    `Sea_10`'s ship shrouds), `ReadAnalogJoystick(..., mode=2)` must project
    //    stick-up along the rope's inward-upward tangent `[-0.32, 0, 0.95]` rather
    //    than world `+Z` (which previously pulled Rayman outward off the rope).
    let read = proc("ReadAnalogJoystick", vec![int(0), real(25.0), real(1.0), real(0.0), real(0.0), int(2), int(0), int(0)]);
    let body = vec![read, set(var(0), field("PadGlobalVector"))];
    let mut w = simple(vec![behavior(1, vec![body])], &[DsgType::Vector]);
    w.main_actor = Some(0);
    let slope_n = Vec3::new(0.95, 0.0, 0.32).normalize();
    w.actors[0].motion.report.wall = Some(crate::dynamics::Touch {
        point: Vec3::ZERO,
        normal: slope_n,
        flags: r3_data::level::collision::flags::CLIMBABLE_WALL,
        ai_type: 0,
        zdm_flags: 0,
        mover: None,
        spo: None,
        actor: None,
    });
    w.input.stick = [0.0, 1.0];
    ticks(&mut w, 1);
    let pad_v = match v(&w, 0, 0) {
        Value::Vector(v) => v,
        other => panic!("expected vector, got {other:?}"),
    };
    assert!(pad_v.dot(slope_n).abs() < 1e-3, "climb stick must be tangent to sloped rope, got dot={}", pad_v.dot(slope_n));
    assert!(pad_v.z > 90.0 && pad_v.x < -25.0, "climb stick up must follow rope slope up-and-inward, got {pad_v:?}");

    // 2. Live `Sea_10` integration check: place Rayman onto the ship's angled rope
    //    net (`node=57`, `n ≈ [0.95, 0, 0.32]`) and hold stick UP; Rayman must climb
    //    smoothly up-and-inward along the slope without detaching or falling back.
    let Ok(dir) = std::env::var("R3_DATA") else { return };
    let lvl = r3_data::level::Level::load(std::path::Path::new(&dir), "sea_10").unwrap();
    let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&lvl).unwrap());
    let mut sw = World::new(&lvl, ai, &chars);
    for _ in 0..30 {
        sw.step(1.0 / 60.0);
    }
    let ray = sw.main_actor.expect("Rayman in sea_10");
    // Place Rayman against the angled rope net (`p0=[15.9,2.6,81.9]..[11.3,10.7,95.4]`),
    // facing `-X` into the netting (`x = 15.6, y = 6.5, z = 83.2` sits right against the net).
    let start_pos = Vec3::new(15.6, 6.5, 83.2);
    sw.actors[ray].transform = crate::spatial::facing(&Mat4::from_translation(start_pos), Vec3::NEG_X, true);
    sw.actors[ray].speed = Vec3::ZERO;
    // Jump into the rope net to engage climbing, then hold stick UP continuously.
    let jump_key = sw.controls.key_for("Key_Sauter");
    for tick in 0..180 {
        sw.input.stick = if tick < 12 { [-1.0, 0.0] } else { [0.0, 1.0] };
        sw.input.world_stick = if tick < 12 { Vec3::NEG_X } else { Vec3::NEG_X };
        sw.input.keys.clear();
        if tick < 4 {
            if let Some(k) = jump_key {
                sw.input.keys.insert(k);
            }
        }
        sw.step(1.0 / 60.0);
    }
    let end_pos = sw.actors[ray].position();
    assert!(
        end_pos.z > start_pos.z + 4.0 && end_pos.x < start_pos.x - 1.2,
        "Rayman must climb up-and-inward along Sea_10 angled rope net without falling off (start={start_pos:?}, end={end_pos:?})"
    );
}

#[test]
fn sea_10_skip_boat_level_awards_full_score_and_restores_hp() {
    let Ok(dir) = std::env::var("R3_DATA") else { return };
    let lvl = r3_data::level::Level::load(std::path::Path::new(&dir), "sea_10").unwrap();
    let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&lvl).unwrap());
    let mut save = crate::SaveState::default();
    save.scalars.insert("save current life".to_owned(), 32);
    save.scalars.insert("save max life".to_owned(), 40);
    let mut sw = World::new(&lvl, ai, &chars);
    sw.load_save(save);
    for _ in 0..10 {
        sw.step(1.0 / 60.0);
    }
    assert!(sw.is_boat_level(), "sea_10 must be detected as the boat level");
    assert_eq!(sw.sea_10_full_score(), 3600, "sea_10 full score must match Levelsea_10 global.Int_121 = 3600");
    let target = sw.skip_sea_10_with_full_score().expect("skip_sea_10_with_full_score must return target map");
    assert_eq!(target, "mount_50");
    assert_eq!(sw.game_flow.save.scores[7], 3600);
    assert!(sw.game_flow.save.scores[0] >= 3600);
    assert_eq!(sw.game_flow.save.scalars.get("save current life").copied(), Some(32), "skipping sea_10 must restore Rayman's real HP instead of boat's 100 HP");
    assert_eq!(sw.game_flow.save.scalars.get("save max life").copied(), Some(40), "skipping sea_10 must restore Rayman's max HP instead of boat's 100 HP");
}

#[test]
fn fixe_position_zde_updates_center_and_overlap() {
    use r3_data::level::collision::ZoneKind;
    let mut set = crate::zones::ZoneSet::default();
    set.zones[ZoneKind::Zde as usize].push(vec![crate::zones::Shape::Sphere {
        centre: Vec3::ZERO,
        radius: 1.5,
        bits: 1,
    }]);
    set.initial[ZoneKind::Zde as usize].push(0);
    let mut w = world(model(vec![], vec![], &[]), 1, 2, &[], HashMap::new());
    w.actors[0].set_position(Vec3::ZERO);
    w.actors[1].set_position(Vec3::new(0.0, -5.0, 4.0));
    w.actors[0].zones = Some(crate::zones::Zones::new(Arc::new(set.clone())));
    w.actors[1].zones = Some(crate::zones::Zones::new(Arc::new(set)));
    let boss = Value::Ptr(Some(w.actors[0].data));
    let fist = Value::Ptr(Some(w.actors[1].data));
    // Initially at origin (0,0,0), ZDE[0] does not touch Fist at (0,-5,4).
    assert_eq!(w.zone_condition("CollidePersoAllZDEWithPersoTypeZDE", &[fist.clone(), boss.clone(), Value::Int(1)], 1), Some(false));
    // `FixePositionZDE(Boss, 1, vec(0, -5, 4))` moves ZDE[0] to match Fist.
    assert!(w.zone_procedure("FixePositionZDE", &[boss.clone(), Value::Int(1), Value::Vector(Vec3::new(0.0, -5.0, 4.0))], 0));
    assert_eq!(
        w.zone_function("GetCenterZDEType", &[boss.clone(), Value::Int(1)], 0),
        Some(Value::Vector(Vec3::new(0.0, -5.0, 4.0)))
    );
    assert_eq!(w.zone_condition("CollidePersoAllZDEWithPersoTypeZDE", &[fist, boss, Value::Int(1)], 1), Some(true));
}

#[test]
fn tower_40_cutscene_cameras_phase1_beacons_phase1_to_2_transition_shake_and_audio() {
    let Ok(dir) = std::env::var("R3_DATA") else { return };
    let lvl = r3_data::level::Level::load(std::path::Path::new(&dir), "tower_40").unwrap();
    let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&lvl).unwrap());
    let mut w = World::new(&lvl, ai.clone(), &chars);

    let reflux_id = w.find("YAM_mRefluxTow40_I1").expect("Reflux in Tower_40");
    let rule_idx = |w: &World| {
        w.actors[reflux_id]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| w.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index)
    };

    // Wake Reflux in the boss arena (`NO_AI = 0`, move Rayman into Phase 1 arena,
    // increment `ODA_Director.Int_190` cleanly) so Reflux plays his full 255-frame
    // intro (`rule[3]`, `state58`), transitions to Phase 1 (`rule[13]` -> `rule[1]`),
    // then Phase 1->2 (`rule[6] -> 31 -> 32 -> 33 -> 5`), Phase 2 punch shake,
    // Reflux audio rolloff, and Phase 3 mega-beam / barrier / dissolve blocks!
    if let Some(m) = w.main_actor {
        w.actors[m].set_position(Vec3::new(0.0, 20.0, -24.0));
    }
    // Let the entry arrival finish or cancel it before triggering Reflux's boss intro.
    if let Some(arr) = w.find("PSY_PSYGenArrival_fromTower30") {
        w.actors[arr].active = false;
    }
    w.actors[reflux_id].custom_bits &= !crate::world::custom_bits::NO_AI;
    if let Some(d) = w.find("ODA_Director") {
        w.actors[d].mind.as_mut().unwrap().vars[190] = Value::Int(1);
    }
    let mut intro_cam_frames = 0usize;
    let mut intro_boss_audio_2d = 0usize;
    for _ in 0..700 {
        w.step(1.0 / 60.0);
        if w.cinemascope && rule_idx(&w) == Some(3) {
            if let Some((_, cam_pos, cam_fwd)) = w.cine.active_camera {
                let to_reflux = (w.actors[reflux_id].position() + Vec3::Z * 10.0 - cam_pos).normalize_or_zero();
                assert!(cam_pos.z > -25.0, "intro cutscene camera must not drop to floor: {cam_pos:?}");
                assert!(cam_fwd.dot(to_reflux) > 0.2, "intro camera must aim at Reflux, dot={}", cam_fwd.dot(to_reflux));
                intro_cam_frames += 1;
            }
            assert!(w.effects.suit_beacons.is_empty(), "suit beacons must not show during intro cutscene");
        }
        for cmd in w.take_sound_commands() {
            if let crate::SoundCommand::Play { actor: Some(a), position, .. } = cmd {
                if a == reflux_id && w.cinemascope && position.is_none() {
                    intro_boss_audio_2d += 1;
                }
            }
        }
        if matches!(rule_idx(&w), Some(1 | 13)) {
            break;
        }
    }
    assert!(intro_cam_frames >= 400, "intro cutscene must track Reflux camera channel, got {intro_cam_frames} frames");
    assert!(intro_boss_audio_2d > 0, "Reflux intro cutscene sounds must play crisp 2D");
    assert!(matches!(rule_idx(&w), Some(1 | 13)), "intro must transition cleanly into Phase 1 (got {:?})", rule_idx(&w));
    w.step(1.0 / 60.0); // let ODA_Director process Int_190 == 0 -> ToggleCinemascopeOff
    assert!(!w.cinemascope, "cinemascope must turn off upon entering Phase 1");

    // 2. Phase 1 Suit Beacons (blue while shield is UP, red while shield is DOWN):
    for _ in 0..10 {
        w.step(1.0 / 60.0);
    }
    assert!(!w.effects.suit_beacons.is_empty(), "Phase 1 shield-up must emit blue LockJaw beacons");
    assert!(
        w.effects.suit_beacons.iter().all(|b| b.color[2] > b.color[0]),
        "Phase 1 shield-up beacons must be electric blue: {:?}",
        w.effects.suit_beacons
    );
    // Shatter shield (`YAM_mRefBlob` -> Reflux enters `rule[4]`):
    let reflux_model_ptr = w.actors[reflux_id].mind.as_ref().unwrap().model;
    let reflux_model = &ai.models[&reflux_model_ptr];
    let rule4_ptr = reflux_model.rules[4].at;
    w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(rule4_ptr);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[34] = Value::Int(w.clock.time_ms as i32); // Int_34 = now (keep 10s shield-down window open)
    w.step(1.0 / 60.0);
    assert!(!w.effects.suit_beacons.is_empty(), "Phase 1 shield-down must emit red Heavy Metal Fist beacons");
    assert!(
        w.effects.suit_beacons.iter().all(|b| b.color[0] > b.color[2]),
        "Phase 1 shield-down beacons must be fiery red: {:?}",
        w.effects.suit_beacons
    );

    // 3. Phase 1 -> Phase 2 cutscene (`rule[4]` lethal Red Fist hit -> `macro@0x39e538`
    //    -> `rule[6]` -> `rule[31]` -> `rule[32]` -> `rule[33]` -> `rule[5]`):
    //    Must complete ALL the way to Phase 2 `rule[5]` WITHOUT skipping, keeping active
    //    camera channels throughout (including `YAM_mRay_Cine_I1.state3` in `rule[32]`)!
    let global_id = w.find("global").unwrap();
    {
        let gm = w.actors[global_id].mind.as_mut().unwrap();
        gm.vars[0] = Value::Int(4); // Heavy Metal Fist
        gm.vars[1] = Value::Int(w.clock.time_ms as i32); // suit start time
        gm.vars[2] = Value::Int(15000); // suit duration 15s
    }
    w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(rule4_ptr);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[34] = Value::Int(w.clock.time_ms as i32);
    w.actors[reflux_id].hit_points = 1;
    w.actors[reflux_id].mind.as_mut().unwrap().vars[32] = Value::Int(1); // Int_32 = 1 HP
    w.actors[reflux_id].collider = Some(crate::Collider {
        hit: true,
        priority: 255,
        kind: 0,
        reals: [50.0, 50.0, 0.0, 0.0],
        vectors: [Vec3::ZERO; 4],
        actors: [w.main_actor, None, None, None],
    });
    let mut saw_rules = std::collections::BTreeSet::new();
    let mut p12_cam_frames = 0usize;
    let mut p12_missing_cam_frames = 0usize;
    for _ in 0..2000 {
        w.step(1.0 / 60.0);
        if let Some(ri) = rule_idx(&w) {
            saw_rules.insert(ri);
            if matches!(ri, 6 | 31 | 32 | 33) {
                if w.cine.active_camera.is_some() {
                    p12_cam_frames += 1;
                } else {
                    p12_missing_cam_frames += 1;
                }
                assert!(w.effects.suit_beacons.is_empty(), "no beacons during Phase 1->2 cutscene");
            }
            if ri == 5 {
                break;
            }
        }
    }
    assert!(
        saw_rules.contains(&6) && saw_rules.contains(&31) && saw_rules.contains(&32) && saw_rules.contains(&33),
        "Phase 1->2 cutscene must traverse rules 6->31->32->33 without stalling, saw {saw_rules:?}"
    );
    assert_eq!(rule_idx(&w), Some(5), "Phase 1->2 cutscene must finish cleanly into Phase 2 rule[5]");
    assert!(!w.cinemascope, "cinemascope must turn off upon entering Phase 2");
    assert!(
        p12_cam_frames > 600 && p12_missing_cam_frames <= 5,
        "Phase 1->2 cutscene camera must follow actor channels continuously (active={p12_cam_frames}, missing={p12_missing_cam_frames})"
    );
    // Let post-cutscene fade-in complete and verify Phase 2 emits ZERO suit beacons!
    for _ in 0..100 {
        w.step(1.0 / 60.0);
    }
    assert!(w.effects.suit_beacons.is_empty(), "Phase 2 must NOT show Phase 1 suit beacons");
    assert!(w.effects.screen_fade < 0.05, "Phase 2 screen fade must clear back to 0.0 (got {})", w.effects.screen_fade);

    // 4. Phase 2 ground punch (`rule[18]`): `ODA_Director` shake collider `kind == 2` must
    //    be intercepted into a subtle view-time shake without flinging `StdCamer` or leaving `Boolean_108` on!
    let dir_id = w.find("ODA_Director").unwrap();
    let cam_z_before = w.camera.position.z;
    w.actors[dir_id].collider = Some(crate::Collider {
        hit: true,
        priority: 100,
        kind: 2,
        reals: [50.0, 1000.0, 0.0, 0.0],
        vectors: [Vec3::ZERO; 4],
        actors: [Some(reflux_id), None, None, None],
    });
    w.step(1.0 / 60.0);
    assert!(
        !w.actors[dir_id].mind.as_ref().unwrap().vars[108].truthy(),
        "ODA_Director.Boolean_108 must be intercepted & cleared so StdCamer is never flung"
    );
    let (shake_off, dyaw, dpitch) = w.camera_shake_offset();
    assert!(
        shake_off.length() > 0.001 && shake_off.length() < 0.35 && dyaw.abs() < 0.015 && dpitch.abs() < 0.015,
        "ground punch must trigger subtle bounded shake, got off={shake_off:?} dyaw={dyaw} dpitch={dpitch}"
    );
    for _ in 0..60 {
        w.step(1.0 / 60.0);
    }
    assert_eq!(w.camera_shake_offset().0, Vec3::ZERO, "subtle shake must decay cleanly to zero");
    assert!(
        (w.camera.position.z - cam_z_before).abs() < 5.0,
        "StdCamer must stay grounded after ground punch (before={cam_z_before}, after={})",
        w.camera.position.z
    );

    // 5. Boss audio wide rolloff check: Reflux animation/script sounds during active fight
    //    must carry `BOSS_ROLLOFF` (`far >= 250.0`) so Phase 1/2/3 attacks are loudly audible!
    let _ = w.take_sound_commands();
    w.emit_anim_sound(reflux_id, 0x0033_001a, -1);
    let cmds = w.take_sound_commands();
    let boss_play = cmds.iter().find_map(|c| match c {
        crate::SoundCommand::Play { actor: Some(a), rolloff, .. } if *a == reflux_id => Some(*rolloff),
        _ => None,
    });
    assert_eq!(
        boss_play,
        Some(Some(crate::sound::BOSS_ROLLOFF)),
        "Reflux fight audio must use wide BOSS_ROLLOFF"
    );

    // 6. Phase 3 Mega-Beam (`rule[25]`), Electric Barrier (`rule[24]`), and Disappearing Blocks (`rule[28]`):
    let model = reflux_model;
    // 6a. `rule[24]` giant 27.5u electric barrier dome
    w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(model.rules[24].at);
    w.step(1.0 / 60.0);
    assert!(
        w.effects.lightning_rings.iter().any(|r| r.end_radius > 20.0),
        "Phase 3 rule[24] must continuously emit giant electric dome rings"
    );
    // 6b. `rule[25]` Mega-Beam (`Boolean_82 = true`, `Float_83 = 35.0`) must keep beam alive continuously > 0.25s!
    w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(model.rules[25].at);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[82] = Value::Bool(true);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[83] = Value::Float(35.0);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[79] = Value::Vector(w.actors[reflux_id].position() + Vec3::Z * 25.0);
    for _ in 0..30 {
        w.step(1.0 / 60.0);
    }
    assert!(
        w.effects.beams.iter().any(|b| b.kind == 10032 && b.start.distance(b.end) > 12.0),
        "Phase 3 rule[25] Mega-Beam must render continuously throughout Boolean_82"
    );
    // 6c. `rule[28]` disappearing blocks: `arcane_dissolve_stage` tracks Act 1 & Act 2 cleanly
    w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(model.rules[28].at);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[33] = Value::Int(w.clock.time_ms as i32);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[71] = Value::Int(1);
    w.step(1.0 / 60.0);
    assert!((w.effects.arcane_dissolve_stage - 1.0).abs() < 0.01, "rule[28] Int_71==1 must set dissolve stage 1.0");
    w.actors[reflux_id].mind.as_mut().unwrap().vars[33] = Value::Int(w.clock.time_ms as i32);
    w.actors[reflux_id].mind.as_mut().unwrap().vars[71] = Value::Int(2);
    w.step(1.0 / 60.0);
    assert!((w.effects.arcane_dissolve_stage - 2.0).abs() < 0.01, "rule[28] Int_71==2 must set dissolve stage 2.0");
}

#[test]
fn lept_15_turret_and_bombing_reticle_plus_volumetric_boss_attacks() {
    let Ok(dir) = std::env::var("R3_DATA") else { return };
    let lvl = r3_data::level::Level::load(std::path::Path::new(&dir), "lept_15").unwrap();
    let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&lvl).unwrap());
    let mut w = World::new(&lvl, ai.clone(), &chars);

    for _ in 0..20 {
        w.step(1.0 / 60.0);
    }
    let ship_id = w.find("NIN_m_SpaceFight_I2").expect("SpaceFight ship in lept_15");
    let reflux_id = w.find("NIN_m_RefluxLept15_I1").expect("Final Reflux in lept_15");

    // 1. Rear Turret phase (`NIN_m_SpaceFight.rule[1]`): end intro cutscene first!
    w.end_cine("");
    if let Some(d) = w.find("ODA_Director") {
        if let Some(v) = w.actors[d].mind.as_mut().unwrap().vars.get_mut(190) {
            *v = Value::Int(0);
        }
    }
    w.cinemascope = false;
    w.cine.active_camera = None;
    w.main_actor = Some(ship_id);
    let sf_model = &ai.models[&w.actors[ship_id].mind.as_ref().unwrap().model];
    w.actors[ship_id].mind.as_mut().unwrap().rule = Some(sf_model.rules[1].at);
    w.step(1.0 / 60.0);
    assert_eq!(w.razorfly_mode(), Some(crate::RazorFlyMode::Turret));
    let ret0 = w.turret_reticle().expect("lept_15 turret must expose live reticle");
    assert!(ret0.aim_point.distance(ret0.muzzle_point) > 25.0);

    // Steering updates `Float_18`/`Float_19` smoothly without jitter under continuous fire.
    let f18_before = w.actors[ship_id].mind.as_ref().unwrap().vars[18].float();
    w.steer_razorfly(100.0, -50.0, 1.0 / 60.0);
    let f18_after = w.actors[ship_id].mind.as_ref().unwrap().vars[18].float();
    assert!((f18_after - f18_before).abs() > 3.0, "steer_razorfly must move lept_15 turret aim");
    // Hold Fire (button 15) with zero mouse/stick motion: `Float_18` must NOT jump randomly!
    w.input.pad_buttons.insert(15);
    for _ in 0..20 {
        w.step(1.0 / 60.0);
        let cur = w.actors[ship_id].mind.as_ref().unwrap().vars[18].float();
        assert!(
            (cur - f18_after).abs() < 0.05,
            "lept_15 turret aim must stay rock-steady while firing without mouse motion (expected {f18_after}, got {cur})"
        );
    }
    w.input.pad_buttons.remove(&15);

    // 2. Bombing phase (`NIN_m_SpaceFight.rule[2]`): bombing reticle tracks `Vector_40`.
    w.end_cine("");
    if let Some(d) = w.find("ODA_Director") {
        if let Some(v) = w.actors[d].mind.as_mut().unwrap().vars.get_mut(190) {
            *v = Value::Int(0);
        }
    }
    w.cinemascope = false;
    w.cine.active_camera = None;
    w.actors[ship_id].mind.as_mut().unwrap().rule = Some(sf_model.rules[2].at);
    w.actors[ship_id].mind.as_mut().unwrap().vars[40] = Value::Vector(Vec3::new(10.0, -40.0, 1.0));
    w.actors[ship_id].mind.as_mut().unwrap().vars[39] = Value::Float(37.5);
    assert_eq!(w.razorfly_mode(), Some(crate::RazorFlyMode::Bombing));
    let bomb_ret = w.turret_reticle().expect("lept_15 bombing mode must expose ground target reticle");
    assert!((bomb_ret.aim_point - Vec3::new(10.0, -40.0, 1.0)).length() < 0.01);
    assert!((bomb_ret.recoil - 0.5).abs() < 0.05);

    // 3. Volumetric boss attacks: flying mine comet, Reflux 2021->2025 sky lightning (NO soap bubble!),
    //    and explosion fireball + smoke!
    if let Some(mine_id) = w.actors.iter().position(|a| a.model.as_deref() == Some("NIN_m_Mine_Lept15")) {
        let m_model = &ai.models[&w.actors[mine_id].mind.as_ref().unwrap().model];
        w.actors[mine_id].active = true;
        w.actors[mine_id].template = false;
        // Real mines set `ActChangeSpoFlag(1, 1)` (actor invisible, SPO visible) and fly inward from Float_8 > 2.
        w.actors[mine_id].spo_flags |= 2;
        w.actors[mine_id].mind.as_mut().unwrap().rule = Some(m_model.rules[1].at);
        w.actors[mine_id].mind.as_mut().unwrap().vars[8] = Value::Float(25.0);
        w.actors[mine_id].mind.as_mut().unwrap().vars[5] = Value::Ptr(Some(w.actors[reflux_id].data));
        w.step(1.0 / 60.0);
        assert!(
            w.effects.volumetric_fx.iter().any(|v| v.kind == crate::VolumetricFxKind::SolarFire),
            "lept_15 homing mines must emit 3D volumetric SolarFire comets even with actor spo_flags bit 1 set"
        );
    }
    // Verify Reflux `rule[3]` (flying bombing phase) exposes his 25u iridescent soap-bubble
    // repel barrier (`boss_shields`), NEVER shoots a straight white `2021`/`2025` line at
    // the ship when bumped, and emits a localized refractive arcane bounce shockwave instead!
    w.effects.beams.clear();
    w.effects.shockwaves.clear();
    if let Some(world_actor) = w.find("World") {
        if let Some(v) = w.actors[world_actor].mind.as_mut().unwrap().vars.get_mut(5) {
            *v = Value::Int(2);
        }
    }
    let r_model = &ai.models[&w.actors[reflux_id].mind.as_ref().unwrap().model];
    w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(r_model.rules[3].at);
    w.actors[reflux_id].custom_bits &= !crate::world::custom_bits::NO_AI;
    w.actors[reflux_id].custom_bits |= 1u64 << 28; // bit 29: active shield bump repel pulse
    w.actors[reflux_id].mind.as_mut().unwrap().vars[23] = Value::Int(w.clock.time_ms as i32);
    let rpos = w.actors[reflux_id].position();
    w.actors[ship_id].set_position(rpos + Vec3::new(0.0, 22.0, 12.0));
    let mut saw_bubble_shield = false;
    let mut saw_bounce_shockwave = false;
    for _ in 0..10 {
        w.step(1.0 / 60.0);
        assert!(
            w.effects.beams.iter().all(|b| b.kind != 2021 && b.kind != 2025),
            "Reflux rule[3] shield repel must never emit a white 2021/2025 line toward the ship"
        );
        if w.effects.boss_shields.iter().any(|s| (s.radius - 25.0).abs() < 0.1 && s.impact_flash > 0.1) {
            saw_bubble_shield = true;
        }
        if w.effects.shockwaves.iter().any(|sw| !sw.is_bomb && sw.light_intensity > 1.0) {
            saw_bounce_shockwave = true;
        }
    }
    assert!(saw_bubble_shield, "Reflux rule[3] must emit a 25u soap-bubble shield with live impact_flash");
    assert!(saw_bounce_shockwave, "Bumping Reflux's 25u shield must emit a localized refractive bounce shockwave");

    // 4. Ground missile/bomb detonation (`emit_bomb_explosion`, triggered by `NIN_m_Bomb_Lept15`
    //    `LaunchAGO(10021)`): must emit an expanding 22u refractive shockwave with strong dynamic
    //    light, volumetric fireballs/smoke, and twin HDR lightning shock rings (deduped for twin calls).
    w.effects.shockwaves.clear();
    w.effects.volumetric_fx.clear();
    w.effects.lightning_rings.clear();
    let blast_pos = Vec3::new(14.0, -35.0, 1.0);
    w.effects.emit_bomb_explosion(blast_pos);
    w.effects.emit_bomb_explosion(blast_pos + Vec3::new(0.4, 0.2, 0.0)); // twin LaunchAGO dedupe check
    assert_eq!(w.effects.shockwaves.len(), 1, "twin bomb LaunchAGO(10021) calls must dedupe into one shockwave");
    let sw = &w.effects.shockwaves[0];
    assert!(sw.is_bomb && sw.end_radius >= 20.0 && sw.light_intensity >= 5.0 && sw.light_radius >= 50.0);
    assert!(w.effects.volumetric_fx.iter().any(|v| v.kind == crate::VolumetricFxKind::SolarFire));
    assert!(w.effects.volumetric_fx.iter().any(|v| v.kind == crate::VolumetricFxKind::BlastFireball));
    assert!(w.effects.volumetric_fx.iter().any(|v| v.kind == crate::VolumetricFxKind::BlastSmoke));
    assert_eq!(w.effects.lightning_rings.len(), 2, "bomb detonation must emit twin HDR blast rings");
}

#[test]
fn lept_15_cutscenes_and_skips_never_softlock() {
    let Ok(dir) = std::env::var("R3_DATA") else { return };
    let lvl = r3_data::level::Level::load(std::path::Path::new(&dir), "lept_15").unwrap();
    let chars = r3_data::level::character::Characters::read(&lvl).unwrap();
    let ai = std::sync::Arc::new(r3_data::level::ai::Ai::read(&lvl).unwrap());

    let rule_of = |w: &World, id: usize| {
        w.actors[id]
            .mind
            .as_ref()
            .and_then(|m| m.rule)
            .and_then(|r| w.ai.behavior_ref(r))
            .filter(|b| !b.reflex)
            .map(|b| b.index)
    };

    // 1. Intro (`cine_lept15_01`) -> SpaceFight rule[1] (via fast-forward skip),
    //    then Phase 1 -> Phase 2 (`cine_lept15_02a` -> `02b` -> `02c`) at normal
    //    speed AND when skipping mid-`cine_lept15_02c` (matching the player log).
    for skip_mid_02c in [false, true] {
        let mut w = World::new(&lvl, ai.clone(), &chars);
        let reflux_id = w.find("NIN_m_RefluxLept15_I1").unwrap();
        let ship_id = w.find("NIN_m_SpaceFight_I2").unwrap();
        let world_id = w.find("World").unwrap();
        let r_model = &ai.models[&w.actors[reflux_id].mind.as_ref().unwrap().model];

        // Skip intro `cine_lept15_01`
        for _ in 0..800 {
            w.set_sound_playback_status(false, false);
            w.step(1.0 / 60.0);
            if !w.cinemascope && w.cine.active_names().is_empty() {
                break;
            }
        }
        assert_eq!(rule_of(&w, ship_id), Some(1), "intro cine must hand off to SpaceFight rule[1]");
        assert!(!w.cinemascope && !w.is_cutscene_skippable());

        // Trigger Phase 1 -> Phase 2 bombing transition (`rule[7]` -> `rule[13]`)
        w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(r_model.rules[7].at);
        w.actors[reflux_id].action_ended = true;

        let mut entered_bombing = false;
        let mut saw_02c = false;
        for _ in 0..1600 {
            if skip_mid_02c && saw_02c && w.is_cutscene_skippable() {
                // Emulate `render/level.rs` fast-forward loop when user presses Skip mid-02c.
                for _ in 0..8 {
                    if !w.is_cutscene_skippable() {
                        break;
                    }
                    w.set_sound_playback_status(false, false);
                    w.step(1.0 / 60.0);
                }
            } else {
                w.set_sound_playback_status(false, false);
                w.step(1.0 / 60.0);
            }
            if w.cine.is_playing("cine_lept15_02c") {
                saw_02c = true;
            }
            if rule_of(&w, reflux_id) == Some(3) && rule_of(&w, ship_id) == Some(2) && !w.cinemascope {
                entered_bombing = true;
                break;
            }
        }
        assert!(
            entered_bombing,
            "lept_15 (skip_mid_02c={skip_mid_02c}) must exit cine_lept15_02c into Reflux rule[3] & SpaceFight rule[2] (got r={:?}, s={:?}, cine={}, active={:?})",
            rule_of(&w, reflux_id),
            rule_of(&w, ship_id),
            w.cinemascope,
            w.cine.active_names()
        );
        assert!(
            w.actors[world_id].mind.as_ref().unwrap().vars[5].int() > 0,
            "bombing phase must have active targets in World.UByte_5"
        );
        assert!(!w.is_cutscene_skippable(), "bombing gameplay must not stay skippable");

        // 2. Bombing complete (`World.UByte_5 == 0`) -> `rule[9]` return-to-flight cutscene
        //    -> `NIN_m_SpaceFight.rule[1]` (with fast-forward skip).
        w.actors[world_id].mind.as_mut().unwrap().vars[5] = Value::Int(0);
        let mut returned_to_flight = false;
        for _ in 0..900 {
            w.set_sound_playback_status(false, false);
            w.step(1.0 / 60.0);
            if rule_of(&w, ship_id) == Some(1) && !w.cinemascope {
                returned_to_flight = true;
                break;
            }
        }
        assert!(
            returned_to_flight,
            "lept_15 rule[9] return-to-flight cutscene must hand back SpaceFight rule[1] (got r={:?}, s={:?}, cine={})",
            rule_of(&w, reflux_id),
            rule_of(&w, ship_id),
            w.cinemascope
        );

        // 3. Boss defeat (`rule[10]` -> `rule[11]` -> `rule[12]` -> `NIN_m_DarkLums_Lept15`
        //    `rule[2]` -> `rule[3]` -> `rule[4]` -> playable `rule[1]` with Rayman!).
        if !skip_mid_02c {
            let darklum_id = w.find("NIN_m_DarkLums_Lept15_I1").unwrap();
            let ray_id = w.find("Rayman").unwrap();
            // Trigger Reflux death branch (`rule[10]` with `macro@0x265fb8` cinemascope ON).
            w.actors[reflux_id].hit_points = 1;
            w.actors[reflux_id].mind.as_mut().unwrap().vars[16] = Value::Int(1);
            w.actors[reflux_id].mind.as_mut().unwrap().rule = Some(r_model.rules[5].at);
            w.actors[reflux_id].collider = Some(crate::collider::Collider {
                hit: true,
                kind: 8,
                priority: 500,
                reals: [0.0; 4],
                vectors: [glam::Vec3::ZERO; 4],
                actors: [None; 4],
            });
            let mut reached_finale = false;
            for _ in 0..1600 {
                w.set_sound_playback_status(false, false);
                w.step(1.0 / 60.0);
                if rule_of(&w, darklum_id) == Some(1) && !w.cinemascope && w.main_actor == Some(ray_id) {
                    reached_finale = true;
                    break;
                }
            }
            assert!(
                reached_finale,
                "lept_15 Reflux defeat cutscene must hand control to Rayman in DarkLums rule[1] (got r={:?}, dl={:?}, main={:?}, ray_z={:.2}, cine={})",
                rule_of(&w, reflux_id),
                rule_of(&w, darklum_id),
                w.main_actor.map(|a| w.actors[a].name.as_str()),
                w.actors[ray_id].position().z,
                w.cinemascope
            );
        }
    }
}



