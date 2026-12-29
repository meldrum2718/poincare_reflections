/// A little drawing app that lets you draw in the poincare disc.
///
/// currently implemented: geodesics
///
/// todo:
///     . add metadata for that which is drawn -- ie color / size / transparency
///     . go to a lower level painting interface . dont use immediate mode -- want blitting like for efficient drawing
///       . or work with textures / texture buffers, should be able to do this within egui, might
///       be handy for now ..
///     . impl hyperbolic translations / reflections
///     . add controls for undo / redo, changing color, brush size, adding reflection
///       planes, translating / rotating, drawing free form, drawing geodesics, drawing hyperbolic circles, drawing geodesics by distinguished point, by two point selection, by selecting boundary points.


use egui::{
    Pos2,
    Color32,
    Key,
    emath::{
        RectTransform,
        Rect,
    }
};
use poincare_reflections::{
    arr::{Scalar, Arr},
    sampling::{
        iid_uniform_sphere,
    },
    vector_geometry::{
        Norm,
        NormSq,
        Sphere,
        poincare_geodesic_sphere_centered_at,
        poincare_geodesic_sphere_containing,
    },
};


const N_DOTS_PER_GEODESIC: usize = 10;
const N_RADIAL_POINTS: usize = 11;



fn main() -> Result<(), eframe::Error> {
    let opts = eframe::NativeOptions::default();
    eframe::run_native(
        "",
        opts,
        Box::new(|_| Box::<PRApp>::default()),
    )
}


struct PRApp {
    geodesics: Vec<Sphere<f32, 2>>
}

impl Default for PRApp {
    fn default() -> Self {
        Self {
            geodesics: vec![]
        }
    }
}

impl eframe::App for PRApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let canvas_rect = ui.available_rect_before_wrap();
            let local_rect = Rect {
                min: Pos2 {x: -1.0, y: -1.0},
                max: Pos2 {x: 1.0, y: 1.0}
            };
            let local_to_canvas = RectTransform::from_to(local_rect, canvas_rect);
            let canvas_to_local = local_to_canvas.inverse();
            let center = canvas_rect.center();

            let inp = ui.input(|i| i.clone());
            let cur_pos = canvas_to_local
                .transform_pos(
                    inp.pointer.hover_pos().unwrap_or(center)
            );

            let x: Arr<Scalar<f32>, 2> = [cur_pos.x, cur_pos.y].into();


            let circle_points = iid_uniform_sphere::<2, N_DOTS_PER_GEODESIC>();

            let painter = ui.painter();

            for n in 1..=N_RADIAL_POINTS {
                let theta = (n as f32) * 2.0 * std::f32::consts::PI / (N_RADIAL_POINTS as f32);
                let x = theta.cos();
                let y = theta.sin();
                let p_canvas = local_to_canvas.transform_pos( Pos2 { x: x, y: y } );
                painter.circle_filled(p_canvas, 2.0, Color32::WHITE);
            }


            // for p in circle_points.0.iter() {
            //     let p_canvas = local_to_canvas.transform_pos( Pos2 {x: p[0].0, y: p[1].0 } );
            //     painter.circle_filled(p_canvas, 2.0, Color32::WHITE);
            // }

            let s = poincare_geodesic_sphere_containing(x);

            draw_hyperbolic_geodesic(
                painter,
                local_to_canvas,
                circle_points,
                &s,
                0.5,
                Color32::WHITE,
            );

            for geodesic in self.geodesics.iter() {
                let circle_points = iid_uniform_sphere::<2, N_DOTS_PER_GEODESIC>();
                draw_hyperbolic_geodesic(
                    painter,
                    local_to_canvas,
                    circle_points,
                    geodesic,
                    0.5,
                    Color32::WHITE,
                );
            }

            if inp.key_down(Key::Space) {
                self.geodesics.push(s);
            }

            painter.circle_filled(center, 1.0, Color32::WHITE);



        });
        ctx.request_repaint();
    }
}

fn draw_hyperbolic_geodesic(
    painter: &egui::Painter,
    local_to_canvas: RectTransform,
    circle_points: Arr<Arr<Scalar<f32>, 2>, N_DOTS_PER_GEODESIC>,
    sphere: &Sphere<f32, 2>,
    draw_radius: f32,
    color: Color32
    ) {

    for p in circle_points.0.into_iter() {
        let mut p = (p * sphere.r) + sphere.c;
        let norm_sq_p = p.norm_sq();
        if norm_sq_p > Scalar(1.0_f32) {
            p = p / norm_sq_p;
        }
        let p_canvas = local_to_canvas.transform_pos( Pos2 {x: p[0].0, y: p[1].0 } );
        painter.circle_filled(p_canvas, draw_radius, color);
    }


}

