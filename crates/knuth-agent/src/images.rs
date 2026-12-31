//! Check image bytes before an input becomes part of the conversation.
use ai::ImageContent;
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader};
use std::io::{self, Cursor, ErrorKind};

fn media_type(bytes: &[u8]) -> io::Result<&'static str> {
    let format = match image::guess_format(bytes) {
        Ok(f @ (ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::Gif | ImageFormat::WebP)) => f,
        _ => {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "Expected PNG, JPEG, GIF or WebP",
            ));
        }
    };
    // A valid header can hide a truncated stream or a corrupt PNG checksum.
    // Keep the decoder's allocation limit and discard pixels after checking.
    ImageReader::with_format(Cursor::new(bytes), format)
        .decode()
        .map_err(|err| io::Error::new(ErrorKind::InvalidData, err))?;
    Ok(format.to_mime_type())
}

/// Check an inline image without changing the original bytes or MIME type.
pub fn validate_prompt_image(image: &ImageContent) -> io::Result<()> {
    let bytes = STANDARD
        .decode(&image.data)
        .map_err(|err| io::Error::new(ErrorKind::InvalidData, err))?;
    if media_type(&bytes)? != image.mime_type {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "Image MIME type does not match its data",
        ));
    }
    Ok(())
}

pub(crate) fn from_file(path: &str) -> io::Result<ImageContent> {
    let bytes = std::fs::read(path)?;
    Ok(ImageContent {
        mime_type: media_type(&bytes)?.into(),
        data: STANDARD.encode(bytes),
    })
}
